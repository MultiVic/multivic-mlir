#pragma once
#include "multivic/Transforms/tiling/Tiling.h"

#undef DEBUG_TYPE
#define DEBUG_TYPE "tile-and-fuse-linalg"

class DepthwiseConvolutionStrategy : public TilingStrategy
{
  public:
    bool match(Operation *op) const override
    {
        // Check for Generic ops with 8 iterator types
        if (auto genericOp = dyn_cast<linalg::GenericOp>(op))
        {
            auto iterators = genericOp.getIteratorTypesArray();
            if (iterators.size() == 8)
            {
                // Expected pattern for Depthwise: P, R, P, P, R, P, R, P
                return iterators[0] == utils::IteratorType::parallel &&
                       iterators[1] == utils::IteratorType::reduction &&
                       iterators[2] == utils::IteratorType::parallel && iterators[3] == utils::IteratorType::parallel &&
                       iterators[4] == utils::IteratorType::reduction &&
                       iterators[5] == utils::IteratorType::parallel &&
                       iterators[6] == utils::IteratorType::reduction && iterators[7] == utils::IteratorType::parallel;
            }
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
        Value filterVal = anchorLinalgOp.getDpsInputs()[1];
        Value outputVal = anchorLinalgOp.getDpsInits()[0];

        auto inShape = cast<ShapedType>(inputVal.getType()).getShape();
        auto fltShape = cast<ShapedType>(filterVal.getType()).getShape();
        auto outShape = cast<ShapedType>(outputVal.getType()).getShape();

        // Expecting 5D shapes for depthwise: e.g. [1, 32, 1, 114, 114]
        if (inShape.size() != 5 || fltShape.size() != 5 || outShape.size() != 5)
            return {};

        int64_t N = outShape[0];
        int64_t F = outShape[1]; // Output Channels (Same as Input Channels in DW)
        int64_t H = outShape[3]; // Output Height
        int64_t W = outShape[4]; // Output Width

        // Filter: [F, 1, 1, KH, KW]
        int64_t KH = fltShape[3];
        int64_t KW = fltShape[4];

        int64_t H_in = inShape[3];
        int64_t W_in = inShape[4];

        int64_t strideH = (H > 0) ? (H_in / H) : 1;
        int64_t strideW = (W > 0) ? (W_in / W) : 1;

        if (strideH < 1)
            strideH = 1;
        if (strideW < 1)
            strideW = 1;

        int64_t bIn = getElemSize(inputVal);
        int64_t bWgt = getElemSize(filterVal);
        int64_t bAcc = getElemSize(outputVal);
        int64_t bFinal = getElemSize(rootLinalgOp.getDpsInits()[0]);

        bool separateOutputBuffer = (rootOp != anchorOp);

        LLVM_DEBUG(llvm::dbgs() << "DW Conv Dimensions: N=" << N << " F=" << F << " H=" << H << " W=" << W << "\n");
        LLVM_DEBUG(llvm::dbgs() << "DW Conv Parameters: KH=" << KH << " KW=" << KW << " StrideH=" << strideH
                                << " StrideW=" << strideW << "\n");

        // Map Logical Dims to Loop Indices
        // For 5D shape [N, F, 1, H, W] -> F is 1, H is 3, W is 4
        int idxF = getLoopIndexForDim(anchorLinalgOp, 1);
        int idxH = getLoopIndexForDim(anchorLinalgOp, 3);
        int idxW = getLoopIndexForDim(anchorLinalgOp, 4);

        if (idxH == -1 || idxW == -1 || idxF == -1)
            return {};

        int64_t numLoops = anchorLinalgOp.getNumLoops();
        TileCost bestCost;

        auto hDivisors = getDivisors(H);
        auto wDivisors = getDivisors(W);
        auto fDivisors = getDivisors(F);

        // Unified Hybrid Tiling Strategy (Depthwise Math)
        for (int64_t tileF : fDivisors)
        {
            for (int64_t tileW : wDivisors)
            {
                for (int64_t tileH : hDivisors)
                {
                    int64_t numTilesH = H / tileH;
                    int64_t numTilesW = W / tileW;
                    int64_t numTilesF = F / tileF;
                    int64_t totalTiles = numTilesH * numTilesW * numTilesF;

                    if (totalTiles < numCores)
                        continue;

                    // B. Memory Calculation (Per Tile)
                    int64_t sizeFinal = 0;
                    if (separateOutputBuffer)
                    {
                        sizeFinal = tileH * tileW * tileF * bFinal;
                    }

                    int64_t sizeAcc = tileH * tileW * tileF * bAcc;

                    // Difference to standard conv: Weights
                    // In a standard conv, weights are [tileF, C_in, KH, KW].
                    // Here, they are just [tileF, 1, 1, KH, KW].
                    int64_t sizeWgt = tileF * KH * KW * bWgt;

                    // Difference to standard conv: Input Slice
                    // In standard conv, input depth is always the FULL C_in.
                    // Here, input depth strictly matches the tiled output channels (tileF).
                    int64_t tHin = (tileH - 1) * strideH + KH;
                    int64_t tWin = (tileW - 1) * strideW + KW;
                    int64_t sizeIn = tHin * tWin * tileF * bIn;

                    int64_t totalMem = sizeIn + sizeWgt + sizeAcc + sizeFinal;

                    if (totalMem <= usableSPM)
                    {
                        // C. Cost Calculation
                        // Difference to standard conv: Data Reuse
                        // Standard Conv: totalIn = (numTilesH * numTilesW) * numTilesF * sizeIn;
                        // Depthwise Conv: There is NO reuse of input channels across F tiles.
                        // The total input loaded is simply the spatial tiles mapped across the whole depth.
                        int64_t totalIn = numTilesH * numTilesW * numTilesF * sizeIn;

                        int64_t totalWgt = totalTiles * sizeWgt;
                        int64_t totalOut = totalTiles * sizeFinal;

                        int64_t currentTransfer = totalIn + totalWgt + totalOut;

                        if (currentTransfer < bestCost.totalTransferBytes)
                        {
                            bestCost.totalTransferBytes = currentTransfer;
                            bestCost.valid = true;

                            SmallVector<int64_t> tileSizes(numLoops, 0);
                            tileSizes[idxH] = tileH;
                            tileSizes[idxW] = tileW;
                            tileSizes[idxF] = tileF;
                            bestCost.loopTileSizes = tileSizes;
                        }
                    }
                }
            }
        }

        LLVM_DEBUG({
            llvm::dbgs() << "Best DW Tile Config: [";
            for (size_t i = 0; i < bestCost.loopTileSizes.size(); ++i)
            {
                llvm::dbgs() << bestCost.loopTileSizes[i] << (i < bestCost.loopTileSizes.size() - 1 ? ", " : "");
            }
            llvm::dbgs() << "]\n";
        });

        return bestCost;
    }
};
