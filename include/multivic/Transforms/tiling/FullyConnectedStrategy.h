#pragma once
#include "multivic/Transforms/tiling/Tiling.h"

#undef DEBUG_TYPE
#define DEBUG_TYPE "tile-and-fuse-linalg"

class FullyConnectedStrategy : public TilingStrategy
{
  public:
    bool match(Operation *op) const override
    {
        // Check for named matmul ops
        if (isa<linalg::MatmulOp, linalg::MatmulTransposeAOp, linalg::MatmulTransposeBOp>(op))
            return true;

        // Check for Generic ops with matmul iterator pattern: [parallel, parallel, reduction]
        // This corresponds to: M (batch), N (output features), K (input features/reduction)
        if (auto genericOp = dyn_cast<linalg::GenericOp>(op))
        {
            auto iterators = genericOp.getIteratorTypesArray();
            if (iterators.size() == 3)
            {
                return iterators[0] == utils::IteratorType::parallel && iterators[1] == utils::IteratorType::parallel &&
                       iterators[2] == utils::IteratorType::reduction;
            }
        }
        return false;
    }

    TileCost getBestTileConfig(Operation *anchorOp, Operation *rootOp, int64_t numCores,
                               int64_t usableSPM) const override
    {
        auto anchorLinalgOp = cast<linalg::LinalgOp>(anchorOp);
        auto rootLinalgOp = cast<linalg::LinalgOp>(rootOp);

        // FC layer: Input[M, K] @ Weights[N, K]^T -> Output[M, N]
        // Or equivalently: Input[M, K] @ Weights[K, N] -> Output[M, N]
        // The generic form has indexing maps that tell us the layout

        if (anchorLinalgOp.getDpsInputs().size() < 2 || anchorLinalgOp.getDpsInits().empty())
            return {};

        Value inputVal = anchorLinalgOp.getDpsInputs()[0];
        Value weightsVal = anchorLinalgOp.getDpsInputs()[1];
        Value outputVal = anchorLinalgOp.getDpsInits()[0];

        auto inShape = cast<ShapedType>(inputVal.getType()).getShape();
        auto wgtShape = cast<ShapedType>(weightsVal.getType()).getShape();
        auto outShape = cast<ShapedType>(outputVal.getType()).getShape();

        if (inShape.size() != 2 || wgtShape.size() != 2 || outShape.size() != 2)
            return {};

        // Extract dimensions from output shape
        int64_t M = outShape[0]; // Batch dimension
        int64_t N = outShape[1]; // Output features

        // Extract K (reduction dimension) from input
        int64_t K = inShape[1]; // Input features

        // Determine Element Sizes
        int64_t bIn = getElemSize(inputVal);
        int64_t bWgt = getElemSize(weightsVal);
        int64_t bAcc = getElemSize(outputVal);
        int64_t bFinal = getElemSize(rootLinalgOp.getDpsInits()[0]);

        bool separateOutputBuffer = (rootOp != anchorOp);

        LLVM_DEBUG(llvm::dbgs() << "FC Dimensions: M=" << M << " N=" << N << " K=" << K << "\n");
        LLVM_DEBUG(llvm::dbgs() << "Element Sizes (bytes): Input=" << bIn << " Weights=" << bWgt << " Output=" << bFinal
                                << "\n");

        // Map Logical Dims to Loop Indices
        // Output is [M, N], so dim 0 -> loop for M, dim 1 -> loop for N
        int idxM = getLoopIndexForDim(anchorLinalgOp, 0);
        int idxN = getLoopIndexForDim(anchorLinalgOp, 1);

        if (idxM == -1 || idxN == -1)
            return {};

        int64_t numLoops = anchorLinalgOp.getNumLoops();

        TileCost bestCost;

        // Tiling strategy for fully connected layers:
        // - We tile along M (batch) and N (output features) dimensions
        // - K (reduction) is NOT tiled - each tile needs full K for correctness
        // - For typical batch=1 inference, we mainly tile N
        //
        // Memory per tile:
        // - Input: tileM * K (need full K for each output element)
        // - Weights: tileN * K (only weights for the output features being computed)
        // - Output: tileM * tileN

        auto mDivisors = getDivisors(M);
        auto nDivisors = getDivisors(N);

        for (int64_t tileN : nDivisors)
        {
            for (int64_t tileM : mDivisors)
            {
                // A. Parallelism Check
                int64_t numTilesM = M / tileM;
                int64_t numTilesN = N / tileN;
                int64_t totalTiles = numTilesM * numTilesN;

                if (totalTiles < numCores)
                    continue;

                // B. Memory Calculation (Per Tile)
                // 1. Input tile: tileM * K (must have full K dimension)
                int64_t sizeIn = tileM * K * bIn;

                // 2. Weights tile: tileN * K
                int64_t sizeWgt = tileN * K * bWgt;

                // 3. Accumulator Buffer
                int64_t sizeAcc = tileM * tileN * bAcc;

                // 4. Output Buffer (if separate from accumulator)
                int64_t sizeFinal = 0;
                if (separateOutputBuffer)
                {
                    sizeFinal = tileM * tileN * bFinal;
                }

                // Check Fit
                int64_t totalMem = sizeIn + sizeWgt + sizeAcc + sizeFinal;

                if (totalMem <= usableSPM)
                {
                    // C. Cost Calculation (Total Data Movement for Layer)
                    // Input: Loaded for every N tile (since each N tile needs full input)
                    int64_t totalIn = numTilesN * (tileM * K * bIn) * numTilesM;
                    // Weights: Loaded once per tile
                    int64_t totalWgt = totalTiles * sizeWgt;
                    // Output: Written once per tile
                    int64_t totalOut = totalTiles * (tileM * tileN * bFinal);

                    int64_t currentTransfer = totalIn + totalWgt + totalOut;

                    // Prefer larger tiles (fewer tiles = less overhead)
                    // If transfer cost is equal, prefer larger tileN (more output reuse)
                    if (currentTransfer < bestCost.totalTransferBytes ||
                        (currentTransfer == bestCost.totalTransferBytes &&
                         totalTiles < (M / bestCost.loopTileSizes[idxM]) * (N / bestCost.loopTileSizes[idxN])))
                    {
                        bestCost.totalTransferBytes = currentTransfer;
                        bestCost.valid = true;

                        // Map logical tile sizes to loop indices
                        SmallVector<int64_t> tileSizes(numLoops, 0);
                        tileSizes[idxM] = tileM;
                        tileSizes[idxN] = tileN;
                        bestCost.loopTileSizes = tileSizes;
                    }
                }
            }
        }

        LLVM_DEBUG({
            if (bestCost.valid)
            {
                llvm::dbgs() << "Best FC Tile Config: [";
                for (size_t i = 0; i < bestCost.loopTileSizes.size(); ++i)
                {
                    llvm::dbgs() << bestCost.loopTileSizes[i] << (i < bestCost.loopTileSizes.size() - 1 ? ", " : "");
                }
                llvm::dbgs() << "]\n";
                llvm::dbgs() << "  Tiles: M=" << (M / bestCost.loopTileSizes[idxM])
                             << " N=" << (N / bestCost.loopTileSizes[idxN]) << "\n";
            }
            else
            {
                llvm::dbgs() << "FC: No valid tiling found for SPM size " << usableSPM << "\n";
            }
        });

        return bestCost;
    }
};
