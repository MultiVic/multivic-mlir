#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "tile-and-fuse-linalg"

namespace mlir::multivic
{
#define GEN_PASS_DEF_TILEANDFUSELINALG
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{

struct LogicalTileConfig
{
    int64_t tileH = 0;
    int64_t tileW = 0;
    int64_t tileF = 0; // For channel tiling strategy
    bool valid = false;
};

// Struct to track the "Cost" of a configuration
struct TileCost
{
    int64_t totalTransferBytes = std::numeric_limits<int64_t>::max();
    int64_t tileMemoryUsage = 0;

    // Sort by lowest transfer cost
    bool operator<(const TileCost &other) const
    {
        return totalTransferBytes < other.totalTransferBytes;
    }
};

struct TileAndFuseCandidate
{
    linalg::LinalgOp rootOp;   // The op to TILE (e.g., Requant)
    linalg::LinalgOp anchorOp; // The op that is the source of the chain (e.g., Conv)
};

// Helper function to get divisors of a dimension, descending order
SmallVector<int64_t> getDivisors(int64_t dim)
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

struct TileAndFuseLinalgPass : public multivic::impl::TileAndFuseLinalgBase<TileAndFuseLinalgPass>
{
    using Base = multivic::impl::TileAndFuseLinalgBase<TileAndFuseLinalgPass>;
    using Base::Base;

    bool isConvolution(Operation *op)
    {
        // Check for named ops
        if (isa<linalg::Conv2DNhwcHwcfOp, linalg::Conv2DNchwFchwOp>(op))
            return true;

        // Check for Generic ops with convolution iterator types
        if (auto genericOp = dyn_cast<linalg::GenericOp>(op))
        {
            // Simple heuristic: look for reductions.
            // In production, you would check specific iterator strings (parallel, parallel, reduction, ...)
            return llvm::any_of(genericOp.getIteratorTypesArray(),
                                [](utils::IteratorType type) { return type == utils::IteratorType::reduction; });
        }
        return false;
    }

    // Scans a Block to find fusion chains.
    // Returns a list of candidates (Root Ops) to tile.
    SmallVector<TileAndFuseCandidate> findCandidates(func::FuncOp funcOp)
    {
        SmallVector<TileAndFuseCandidate> candidates;

        funcOp.walk([&](linalg::LinalgOp op) {
            // We start by looking for the "Anchor" (The Convolution)
            if (!isConvolution(op))
                return WalkResult::advance();

            // Trace usages downwards to find the terminal Consumer (The Root)
            // We assume a simple straight-line chain for this example: Conv -> [Bias -> Requant]
            Operation *currentOp = op;
            Operation *rootOp = op;

            // Greedy walk down: keep going as long as there is exactly one user
            // and that user is an elementwise Linalg op.
            while (true)
            {
                if (!currentOp->hasOneUse())
                    break; // Branching? Stop.
                Operation *user = *currentOp->getUsers().begin();

                if (!isa<linalg::LinalgOp>(user))
                    break; // Not a Linalg op? Stop.

                // Check if user is Elementwise (fusible)
                if (!isElementwise(cast<linalg::LinalgOp>(user)))
                    break;

                currentOp = user;
                rootOp = user;
            }

            // If we found a chain, add it
            // Note: rootOp might be the Conv itself if no consumers exist.
            candidates.push_back({cast<linalg::LinalgOp>(rootOp), op});

            return WalkResult::advance();
        });

        return candidates;
    }

    // Predicate to decide if we should fuse a specific producer
    // This is where you blacklist 'tensor.pad'
    bool shouldFuseProducer(Operation *producerOp)
    {
        // strict check: Do NOT fuse padding.
        // We want padding to run on the management core or global memory.
        if (isa<tensor::PadOp>(producerOp))
            return false;

        // Only fuse Linalg ops (Convs, Bias, etc.)
        return isa<linalg::LinalgOp>(producerOp);
    }

    // Helper to get element size in bytes for a specific value
    int64_t getElemSize(Value v)
    {
        auto type = cast<ShapedType>(v.getType());
        return std::max((int64_t)1, (int64_t)type.getElementType().getIntOrFloatBitWidth() / 8);
    }

    // Helper: Find loop index for a dimension in the output map
    int getLoopIndexForDim(linalg::LinalgOp op, int dimIdx)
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

    LogicalTileConfig calculateDynamicTileSizes(TileAndFuseCandidate candidate)
    {
        linalg::LinalgOp anchorOp = candidate.anchorOp;
        linalg::LinalgOp rootOp = candidate.rootOp;

        int64_t kNumCores = this->numCores;
        int64_t kUsableSPM = this->spmSize - this->reservedSlack;

        // Extract dimensions
        // TODO Assuming Conv2D on NCHW
        // Loops: Batch(0), OutChannel(1), Height(2), Width(3), InChannel(4), KH(5), KW(6)
        // We only tile parallel loops: Batch(0), OutChannel(1), Height(2), Width(3)

        if (anchorOp.getDpsInputs().size() < 2 || anchorOp.getDpsInits().empty())
            return {};

        Value inputVal = anchorOp.getDpsInputs()[0];
        Value filterVal = anchorOp.getDpsInputs()[1];
        Value outputVal = anchorOp.getDpsInits()[0];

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
        int64_t bIn = getElemSize(anchorOp.getDpsInputs()[0]);
        int64_t bWgt = getElemSize(anchorOp.getDpsInputs()[1]);
        int64_t bAcc = getElemSize(anchorOp.getDpsInits()[0]);
        int64_t bFinal = getElemSize(rootOp.getDpsInits()[0]);

        bool separateOutputBuffer = (rootOp.getOperation() != anchorOp.getOperation());

        llvm::outs() << "Conv Dimensions: N=" << N << " F=" << F << " H=" << H << " W=" << W << "\n";
        llvm::outs() << "Conv Parameters: C_in=" << C_in << " KH=" << KH << " KW=" << KW << " StrideH=" << strideH
                     << " StrideW=" << strideW << "\n";
        llvm::outs() << "Element Sizes (bytes): Input=" << bIn << " Filter=" << bWgt << " Output=" << bFinal << "\n";

        // Map Logical Dims to Loop Indices
        int idxH = getLoopIndexForDim(anchorOp, 2);
        int idxW = getLoopIndexForDim(anchorOp, 3);
        int idxF = getLoopIndexForDim(anchorOp, 1);

        if (idxH == -1 || idxW == -1)
            return {};

        int64_t numLoops = anchorOp.getNumLoops();
        SmallVector<int64_t> tileSizes(numLoops, 0);

        LogicalTileConfig bestConfig;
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
                if (totalTiles < kNumCores)
                    continue;

                if (totalTiles % kNumCores != 0)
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

                if (totalMem <= kUsableSPM)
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
                        bestCost.tileMemoryUsage = totalMem;
                        bestConfig = {tileH, tileW, 0, true};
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

                if (totalMem <= kUsableSPM)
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
                        bestCost.tileMemoryUsage = totalMem;
                        bestConfig = {0, 0, tileF, true};
                    }
                }
            }
        }

        if (bestConfig.valid)
        {
            return bestConfig;
        }

        return {};
    }

    LogicalResult applyTileAndFuse(RewriterBase &rewriter, TileAndFuseCandidate candidate, LogicalTileConfig tileConfig)
    {
        // A. Tile the Root (Reverse Tiling)
        // ---------------------------------------------------------
        // Define tile sizes. In production, these should be derived from the 'anchorOp'
        // or passed as pass options.
        SmallVector<OpFoldResult> tileSizesAttr;
        tileSizesAttr.push_back(rewriter.getIndexAttr(0));                // N dimension (not tiled)
        tileSizesAttr.push_back(rewriter.getIndexAttr(tileConfig.tileF)); // F dimension
        tileSizesAttr.push_back(rewriter.getIndexAttr(tileConfig.tileH)); // H dimension
        tileSizesAttr.push_back(rewriter.getIndexAttr(tileConfig.tileW)); // W dimension

        scf::SCFTilingOptions options;
        options.setTileSizes(tileSizesAttr);

        // Use scf.forall (Parallel Loop)
        FailureOr<scf::SCFTilingResult> tilingResult =
            tileUsingSCF(rewriter, cast<TilingInterface>(candidate.rootOp.getOperation()), options);

        if (failed(tilingResult))
            return failure();

        // The tiling transformation replaces the original rootOp with the loop.
        // We must now fuse the producers *inside* that loop.

        // B. Greedy Backwards Fusion
        // ---------------------------------------------------------
        // We maintain a worklist of ops inside the loop that need their producers fused.
        SmallVector<Operation *> opsToFuse;

        // Start with the tiled root op (it is the last op in the list of tiledOps)
        opsToFuse.push_back(tilingResult->tiledOps.back());

        while (!opsToFuse.empty())
        {
            Operation *currentTiledOp = opsToFuse.pop_back_val();

            // Iterate over operands to find producers
            for (OpOperand &operand : currentTiledOp->getOpOperands())
            {
                Operation *producer = operand.get().getDefiningOp();
                if (!producer)
                    continue;

                // 1. Check if we crossed the boundary (e.g. padding)
                // If it's a slice (from tiling), look through it to the original producer
                Operation *originalProducer = producer;
                if (auto sliceOp = dyn_cast<tensor::ExtractSliceOp>(producer))
                {
                    originalProducer = sliceOp.getSource().getDefiningOp();
                }

                if (!originalProducer || !shouldFuseProducer(originalProducer))
                    continue;

                // 2. Perform the Fusion
                // fuseProducerOfTensor pulls the producer INSIDE the loop.
                // It returns the new fused op (and potentially a new slice op).
                FailureOr<linalg::FusionInfo> fusionRes = linalg::fuseProducerOfTensor(rewriter, operand);

                if (succeeded(fusionRes))
                {
                    // The fusion result contains the new fused producer.
                    // Add it to the worklist so WE CAN FUSE ITS PRODUCERS TOO.
                    // This gives you the recursive "Chain" fusion (Requant -> Bias -> Conv).
                    if (fusionRes->fusedProducer)
                    {
                        opsToFuse.push_back(fusionRes->fusedProducer);
                    }
                }
            }
        }

        // C. Cleanup
        // ---------------------------------------------------------
        // The original ops are still in the IR (outside the loop).
        // We can remove them if they have no other users.
        rewriter.replaceOp(candidate.rootOp, tilingResult->replacements); // Remove original root
        // Note: Other producers (Conv) will be removed by Canonicalization passes later
        // if they become dead code.

        return success();
    }

    void runOnOperation() override
    {
        func::FuncOp funcOp = getOperation();
        IRRewriter rewriter(&getContext());

        // 1. Analysis
        SmallVector<TileAndFuseCandidate> candidates = findCandidates(funcOp);

        // 2. Transformation
        // Iterate backwards or carefully to avoid invalidating iterators
        for (auto &candidate : candidates)
        {
            LogicalTileConfig tileConfig = calculateDynamicTileSizes(candidate);
            llvm::outs() << "Calculated Tile Sizes: [H = " << tileConfig.tileH << ", W = " << tileConfig.tileW
                         << ", F = " << tileConfig.tileF << "]" << "\n";

            if (failed(applyTileAndFuse(rewriter, candidate, tileConfig)))
            {
                // In a real compiler, you might emit a warning or remark here
                llvm::errs() << "Warning: Failed to tile and fuse candidate root operation.\n";
                continue;
            }
        }
    }
};
} // namespace

namespace mlir::multivic
{
std::unique_ptr<Pass> createTileAndFuseLinalgPass()
{
    return std::make_unique<TileAndFuseLinalgPass>();
}
} // namespace mlir::multivic
