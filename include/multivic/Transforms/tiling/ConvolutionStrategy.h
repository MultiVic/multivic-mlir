#pragma once
#include "multivic/Transforms/tiling/Tiling.h"

class ConvolutionStrategy : public TilingStrategy
{
  public:
    bool match(Operation *op) const override
    {
        // Check for named ops
        if (isa<linalg::Conv2DNhwcHwcfOp, linalg::Conv2DNchwFchwOp>(op))
            return true;

        // Check for Generic ops with convolution iterator types
        if (auto genericOp = dyn_cast<linalg::GenericOp>(op))
        {
            // Check for explicit Conv2D iterator pattern: [reduction, parallel, parallel, reduction, parallel,
            // reduction, parallel] This corresponds to: Batch, OutChannel, Height, Width, InChannel, KernelH, KernelW
            // (NCHW format)
            auto iterators = genericOp.getIteratorTypesArray();
            if (iterators.size() == 7)
            {
                return iterators[0] == utils::IteratorType::reduction &&
                       iterators[1] == utils::IteratorType::parallel && iterators[2] == utils::IteratorType::parallel &&
                       iterators[3] == utils::IteratorType::reduction &&
                       iterators[4] == utils::IteratorType::parallel &&
                       iterators[5] == utils::IteratorType::reduction && iterators[6] == utils::IteratorType::parallel;
            }
        }
        return false;
    }

    TileCost getBestTileConfig(Operation *anchorOp, Operation *rootOp, int64_t numCores,
                               int64_t usableSPM) const override
    {
        auto anchorLinalgOp = cast<linalg::LinalgOp>(anchorOp);
        auto rootLinalgOp = cast<linalg::LinalgOp>(rootOp);

        // Extract dimensions
        // TODO Assuming Conv2D on NCHW
        // Loops: Batch(0), OutChannel(1), Height(2), Width(3), InChannel(4), KH(5), KW(6)
        // We only tile parallel loops: Batch(0), OutChannel(1), Height(2), Width(3)

        if (anchorLinalgOp.getDpsInputs().size() < 2 || anchorLinalgOp.getDpsInits().empty())
            return {};

        Value inputVal = anchorLinalgOp.getDpsInputs()[0];
        Value filterVal = anchorLinalgOp.getDpsInputs()[1];
        Value outputVal = anchorLinalgOp.getDpsInits()[0];

        auto inShape = cast<ShapedType>(inputVal.getType()).getShape();
        auto fltShape = cast<ShapedType>(filterVal.getType()).getShape();
        auto outShape = cast<ShapedType>(outputVal.getType()).getShape();

        if (inShape.size() != 4 || fltShape.size() != 4 || outShape.size() != 4)
            return {};

        int64_t N = outShape[0];
        int64_t F = outShape[1]; // Output Channels
        int64_t H = outShape[2]; // Output Height
        int64_t W = outShape[3]; // Output Width

        // Filter: [F, C_in, KH, KW]
        // Note: F should match outShape[1].
        int64_t C_in = fltShape[1];
        int64_t KH = fltShape[2];
        int64_t KW = fltShape[3];

        // Estimate Stride (H_in / H_out)
        int64_t H_in = inShape[2];
        int64_t W_in = inShape[3];
        // Simple heuristic: stride = input / output
        // (Ignoring padding effects for rough estimation)
        int64_t strideH = (H > 0) ? (H_in / H) : 1;
        int64_t strideW = (W > 0) ? (W_in / W) : 1;

        if (strideH < 1)
            strideH = 1;
        if (strideW < 1)
            strideW = 1;

        // Determine Element Sizes
        int64_t bIn = getElemSize(anchorLinalgOp.getDpsInputs()[0]);
        int64_t bWgt = getElemSize(anchorLinalgOp.getDpsInputs()[1]);
        int64_t bAcc = getElemSize(anchorLinalgOp.getDpsInits()[0]);
        int64_t bFinal = getElemSize(rootLinalgOp.getDpsInits()[0]);

        bool separateOutputBuffer = (rootOp != anchorOp);

        llvm::outs() << "Conv Dimensions: N=" << N << " F=" << F << " H=" << H << " W=" << W << "\n";
        llvm::outs() << "Conv Parameters: C_in=" << C_in << " KH=" << KH << " KW=" << KW << " StrideH=" << strideH
                     << " StrideW=" << strideW << "\n";
        llvm::outs() << "Element Sizes (bytes): Input=" << bIn << " Filter=" << bWgt << " Output=" << bFinal << "\n";

        // Map Logical Dims to Loop Indices
        int idxH = getLoopIndexForDim(anchorLinalgOp, 2);
        int idxW = getLoopIndexForDim(anchorLinalgOp, 3);
        int idxF = getLoopIndexForDim(anchorLinalgOp, 1);

        if (idxH == -1 || idxW == -1)
            return {};

        int64_t numLoops = anchorLinalgOp.getNumLoops();
        SmallVector<int64_t> tileSizes(numLoops, 0);

        TileCost bestCost;

        // Strategy A: Spatial Tiling (Tile H and W, keep N and F intact)
        auto hDivisors = getDivisors(H);
        auto wDivisors = getDivisors(W);

        for (int64_t tileW : wDivisors)
        {
            for (int64_t tileH : hDivisors)
            {
                // A. Parallelism
                int64_t numTilesH = H / tileH;
                int64_t numTilesW = W / tileW;
                int64_t totalTiles = numTilesH * numTilesW;
                if (totalTiles < numCores)
                    continue;

                if (totalTiles % numCores != 0)
                    continue; // TODO For simplicity, we want to always have full utilization

                // B. Memory Calculation (Per Tile)
                // 1. Output Buffer (Final result)
                int64_t sizeFinal = 0;
                if (separateOutputBuffer)
                {
                    sizeFinal = tileH * tileW * F * bFinal;
                }

                // 2. Accumulator Buffer (Intermediate)
                // The fusion chain (Conv->Bias->Requant) needs this intermediate buffer in SPM.
                int64_t sizeAcc = tileH * tileW * F * bAcc;

                // 3. Weights (Full)
                int64_t sizeWgt = F * C_in * KH * KW * bWgt;

                // 4. Input Tile (With Halo)
                int64_t tHin = (tileH - 1) * strideH + KH;
                int64_t tWin = (tileW - 1) * strideW + KW;
                int64_t sizeIn = tHin * tWin * C_in * bIn;

                // Check Fit
                // Note: We need space for Input + Weights + Accumulator.
                // The Output buffer usually reuses the Accumulator space or is much smaller.
                // Conservative check: Sum them all.
                int64_t totalMem = sizeIn + sizeWgt + sizeAcc + sizeFinal;

                if (totalMem <= usableSPM)
                {
                    // C. Cost Calculation (Total Data Movement for Layer)
                    // Input: Loaded for every tile (redundant halo reads)
                    int64_t totalIn = totalTiles * sizeIn;
                    // Weights: Loaded for every tile (assuming no broadcast/multicast opt)
                    int64_t totalWgt = totalTiles * sizeWgt;
                    // Output: Copied back to main memory once per tile
                    int64_t totalOut = totalTiles * sizeFinal;

                    int64_t currentTransfer = totalIn + totalWgt + totalOut;

                    if (currentTransfer < bestCost.totalTransferBytes)
                    {
                        bestCost.totalTransferBytes = currentTransfer;
                        bestCost.valid = true;

                        // Map logical tile sizes to loop indices
                        tileSizes[idxH] = tileH;
                        tileSizes[idxW] = tileW;
                        bestCost.loopTileSizes = tileSizes;
                    }
                }
            }
        }

        // Strategy B: Channel Tiling (Tile F, keep N, H, W intact)
        if (idxF != -1)
        {
            auto fDivisors = getDivisors(F);
            for (int64_t tileF : fDivisors)
            {
                if (tileF == F)
                    continue;

                // Memory: Full Spatial Input, Tiled Weights, Tiled Acc
                // Note: We process the FULL image in one go, but only a subset of channels.

                int64_t sizeAcc = H * W * tileF * bAcc; // Huge accumulator!
                int64_t sizeWgt = tileF * C_in * KH * KW * bWgt;
                int64_t sizeIn = inShape[2] * inShape[3] * C_in * bIn;

                int64_t totalMem = sizeIn + sizeWgt + sizeAcc;

                if (totalMem <= usableSPM)
                {
                    int64_t numTilesF = F / tileF;

                    // Cost:
                    // Input is loaded once (shared) or reloaded if serialized?
                    // Assuming simple scheduling: Loaded for each F-tile pass.
                    int64_t totalIn = numTilesF * sizeIn;
                    int64_t totalWgt = numTilesF * sizeWgt;
                    int64_t totalOut = H * W * F * bFinal;

                    int64_t currentTransfer = totalIn + totalWgt + totalOut;

                    if (currentTransfer < bestCost.totalTransferBytes)
                    {
                        bestCost.totalTransferBytes = currentTransfer;
                        bestCost.valid = true;

                        // Map logical tile sizes to loop indices
                        tileSizes[idxF] = tileF;
                        bestCost.loopTileSizes = tileSizes;
                    }
                }
            }
        }

        return bestCost;
    }

  private:
    // Helper to get element size in bytes for a specific value
    int64_t getElemSize(Value v) const
    {
        auto type = cast<ShapedType>(v.getType());
        return std::max((int64_t)1, (int64_t)type.getElementType().getIntOrFloatBitWidth() / 8);
    }

    // Helper: Find loop index for a dimension in the output map
    int getLoopIndexForDim(linalg::LinalgOp op, int dimIdx) const
    {
        // We inspect the map for the Output (DpsInit)
        // DpsInits starts after DpsInputs. Usually it's the last operand.
        auto map = op.getIndexingMapsArray().back(); // Assumes single output
        auto expr = map.getResult(dimIdx);
        if (auto dimExpr = dyn_cast<AffineDimExpr>(expr))
        {
            return dimExpr.getPosition();
        }
        return -1;
    }

    // Helper function to get divisors of a dimension, descending order
    SmallVector<int64_t> getDivisors(int64_t dim) const
    {
        SmallVector<int64_t> divisors;
        for (int64_t i = 1; i * i <= dim; ++i)
        {
            if (dim % i == 0)
            {
                divisors.push_back(i);
                if (i * i != dim)
                    divisors.push_back(dim / i);
            }
        }
        std::sort(divisors.begin(), divisors.end(), std::greater<int64_t>());
        return divisors;
    }
};
