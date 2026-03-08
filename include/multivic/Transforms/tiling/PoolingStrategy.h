#pragma once
#include "multivic/Transforms/tiling/Tiling.h"

#undef DEBUG_TYPE
#define DEBUG_TYPE "tile-and-fuse-linalg"

/// Tiling strategy for 2D pooling operations (max pool, avg pool) in NCHW format.
///
/// Matches linalg.generic ops with the pooling iterator pattern:
///   [parallel, parallel, parallel, parallel, reduction, reduction]
///   corresponding to: N, C, H_out, W_out, KH, KW
///
/// The input is accessed with strided indexing maps of the form:
///   (d0, d1, d2, d3, d4, d5) -> (d0, d1, d2 * strideH + d4, d3 * strideW + d5)
/// where d4, d5 are the reduction (window) dimensions.
///
/// This ensures pooling operations are tiled and distributed to worker cores
/// rather than running sequentially on the management core.
class PoolingStrategy : public TilingStrategy
{
  public:
    bool match(Operation *op) const override
    {
        // Check for Generic ops with pooling iterator pattern:
        // [parallel, parallel, parallel, parallel, reduction, reduction]
        if (auto genericOp = dyn_cast<linalg::GenericOp>(op))
        {
            auto iterators = genericOp.getIteratorTypesArray();
            if (iterators.size() != 6)
                return false;

            bool patternMatch =
                iterators[0] == utils::IteratorType::parallel && iterators[1] == utils::IteratorType::parallel &&
                iterators[2] == utils::IteratorType::parallel && iterators[3] == utils::IteratorType::parallel &&
                iterators[4] == utils::IteratorType::reduction && iterators[5] == utils::IteratorType::reduction;

            if (!patternMatch)
                return false;

            // Verify shapes: Input 4D, Window 2D, Output 4D
            if (genericOp.getNumDpsInputs() != 2 || genericOp.getNumDpsInits() != 1)
                return false;

            auto inputType = dyn_cast<ShapedType>(genericOp.getDpsInputs()[0].getType());
            auto windowType = dyn_cast<ShapedType>(genericOp.getDpsInputs()[1].getType());
            auto outputType = dyn_cast<ShapedType>(genericOp.getDpsInits()[0].getType());

            if (!inputType || !windowType || !outputType)
                return false;

            return inputType.getRank() == 4 && windowType.getRank() == 2 && outputType.getRank() == 4;
        }
        return false;
    }

    TileCost getBestTileConfig(Operation *anchorOp, Operation *rootOp, int64_t numCores,
                               int64_t usableSPM) const override
    {
        auto anchorLinalgOp = cast<linalg::LinalgOp>(anchorOp);
        auto rootLinalgOp = cast<linalg::LinalgOp>(rootOp);

        if (anchorLinalgOp.getDpsInputs().size() < 2 || anchorLinalgOp.getDpsInits().empty())
            return {};

        Value inputVal = anchorLinalgOp.getDpsInputs()[0];
        Value windowVal = anchorLinalgOp.getDpsInputs()[1];
        Value outputVal = anchorLinalgOp.getDpsInits()[0];

        auto inShape = cast<ShapedType>(inputVal.getType()).getShape();
        auto winShape = cast<ShapedType>(windowVal.getType()).getShape();
        auto outShape = cast<ShapedType>(outputVal.getType()).getShape();

        if (inShape.size() != 4 || winShape.size() != 2 || outShape.size() != 4)
            return {};

        // Output: [N, C, H_out, W_out]
        int64_t N = outShape[0];
        int64_t C = outShape[1];
        int64_t H = outShape[2]; // Output Height
        int64_t W = outShape[3]; // Output Width

        // Window: [KH, KW]
        int64_t KH = winShape[0];
        int64_t KW = winShape[1];

        // Input: [N, C, H_in, W_in]
        int64_t H_in = inShape[2];
        int64_t W_in = inShape[3];

        // Estimate stride from input/output spatial ratio
        int64_t strideH = (H > 0) ? (H_in / H) : 1;
        int64_t strideW = (W > 0) ? (W_in / W) : 1;
        if (strideH < 1)
            strideH = 1;
        if (strideW < 1)
            strideW = 1;

        // Element sizes
        int64_t bIn = getElemSize(inputVal);
        int64_t bOut = getElemSize(outputVal);
        int64_t bFinal = getElemSize(rootLinalgOp.getDpsInits()[0]);
        int64_t bWin = getElemSize(windowVal);

        bool separateOutputBuffer = (rootOp != anchorOp);

        LLVM_DEBUG(llvm::dbgs() << "Pool Dimensions: N=" << N << " C=" << C << " H=" << H << " W=" << W << "\n");
        LLVM_DEBUG(llvm::dbgs() << "Pool Parameters: KH=" << KH << " KW=" << KW << " StrideH=" << strideH
                                << " StrideW=" << strideW << "\n");
        LLVM_DEBUG(llvm::dbgs() << "Element Sizes (bytes): Input=" << bIn << " Output=" << bFinal << "\n");

        // Map logical dims to loop indices
        // Output map: (d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3)
        int idxC = getLoopIndexForDim(anchorLinalgOp, 1);
        int idxH = getLoopIndexForDim(anchorLinalgOp, 2);
        int idxW = getLoopIndexForDim(anchorLinalgOp, 3);

        if (idxH == -1 || idxW == -1 || idxC == -1)
            return {};

        int64_t numLoops = anchorLinalgOp.getNumLoops();

        TileCost bestCost;

        // Explore tiling combinations over C, H, W
        // (N is typically 1 for inference, so we don't tile it)
        auto cDivisors = getDivisors(C);
        auto hDivisors = getDivisors(H);
        auto wDivisors = getDivisors(W);

        for (int64_t tileC : cDivisors)
        {
            for (int64_t tileW : wDivisors)
            {
                for (int64_t tileH : hDivisors)
                {
                    // A. Parallelism check
                    int64_t numTilesC = C / tileC;
                    int64_t numTilesH = H / tileH;
                    int64_t numTilesW = W / tileW;
                    int64_t totalTiles = numTilesC * numTilesH * numTilesW;

                    if (totalTiles < numCores)
                        continue;

                    // B. Memory calculation per tile
                    // Input tile with halo for pooling window
                    int64_t tHin = (tileH - 1) * strideH + KH;
                    int64_t tWin = (tileW - 1) * strideW + KW;
                    int64_t sizeIn = N * tileC * tHin * tWin * bIn;

                    // Window (constant, typically tiny)
                    int64_t sizeWin = KH * KW * bWin;

                    // Output / accumulator
                    int64_t sizeAcc = N * tileC * tileH * tileW * bOut;

                    // Separate output buffer if there are fused consumers
                    int64_t sizeFinal = 0;
                    if (separateOutputBuffer)
                    {
                        sizeFinal = N * tileC * tileH * tileW * bFinal;
                    }

                    int64_t totalMem = sizeIn + sizeWin + sizeAcc + sizeFinal;

                    if (totalMem <= usableSPM)
                    {
                        // C. Cost: total data movement
                        int64_t totalIn = totalTiles * sizeIn;
                        int64_t totalOut = totalTiles * (N * tileC * tileH * tileW * bFinal);
                        int64_t currentTransfer = totalIn + totalOut;

                        if (currentTransfer < bestCost.totalTransferBytes)
                        {
                            bestCost.totalTransferBytes = currentTransfer;
                            bestCost.valid = true;

                            SmallVector<int64_t> tileSizes(numLoops, 0);
                            tileSizes[idxC] = tileC;
                            tileSizes[idxH] = tileH;
                            tileSizes[idxW] = tileW;
                            bestCost.loopTileSizes = tileSizes;
                        }
                    }
                }
            }
        }

        LLVM_DEBUG({
            if (bestCost.valid)
            {
                llvm::dbgs() << "Best Pool Tile Config: [";
                for (size_t i = 0; i < bestCost.loopTileSizes.size(); ++i)
                {
                    llvm::dbgs() << bestCost.loopTileSizes[i] << (i < bestCost.loopTileSizes.size() - 1 ? ", " : "");
                }
                llvm::dbgs() << "]\n";
                llvm::dbgs() << "  Tiles: C=" << (C / bestCost.loopTileSizes[idxC])
                             << " H=" << (H / bestCost.loopTileSizes[idxH])
                             << " W=" << (W / bestCost.loopTileSizes[idxW]) << "\n";
            }
            else
            {
                llvm::dbgs() << "Pool: No valid tiling found for SPM size " << usableSPM << "\n";
            }
        });

        return bestCost;
    }
};
