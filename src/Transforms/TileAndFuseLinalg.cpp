#include "multivic/Transforms/Passes.h"

#include "multivic/Transforms/tiling/ConvolutionStrategy.h"
#include "multivic/Transforms/tiling/DepthwiseConvolutionStrategy.h"
#include "multivic/Transforms/tiling/FullyConnectedStrategy.h"
#include "multivic/Transforms/tiling/PoolingStrategy.h"

#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#undef DEBUG_TYPE
#define DEBUG_TYPE "tile-and-fuse-linalg"

namespace mlir::multivic
{
#define GEN_PASS_DEF_TILEANDFUSELINALG
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{

struct TileAndFuseCandidate
{
    Operation *rootOp;   // The op to TILE (e.g., Requant)
    Operation *anchorOp; // The op that is the source of the chain (e.g., Conv)
};

struct TileAndFuseLinalgPass : public multivic::impl::TileAndFuseLinalgBase<TileAndFuseLinalgPass>
{
    using Base = multivic::impl::TileAndFuseLinalgBase<TileAndFuseLinalgPass>;
    using Base::Base;

    // Scans a Block to find fusion chains.
    // Returns a list of candidates (Root Ops) to tile.
    SmallVector<TileAndFuseCandidate> findCandidates(func::FuncOp funcOp,
                                                     const std::vector<std::unique_ptr<TilingStrategy>> &strategies)
    {
        SmallVector<TileAndFuseCandidate> candidates;

        funcOp.walk([&](linalg::LinalgOp op) {
            // Check if we have a strategy for this op
            bool hasStrategy = llvm::any_of(strategies, [&](auto &s) { return s->match(op); });
            if (!hasStrategy)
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

                // Allow looking through shape-only operations (collapse/expand)
                // These are just view changes with no computation
                if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(user))
                {
                    currentOp = user;
                    continue;
                }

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
            candidates.push_back({rootOp, op.getOperation()});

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

    LogicalResult applyTileAndFuse(RewriterBase &rewriter, TileAndFuseCandidate candidate, const TileCost &config,
                                   const std::vector<std::unique_ptr<TilingStrategy>> &strategies)
    {
        // A. Tile the Root (Reverse Tiling)
        // ---------------------------------------------------------
        // Define tile sizes. In production, these should be derived from the 'anchorOp'
        // or passed as pass options.
        SmallVector<OpFoldResult> tileSizesAttr;
        for (int64_t ts : config.loopTileSizes)
        {
            tileSizesAttr.push_back(rewriter.getIndexAttr(ts));
        }

        scf::SCFTilingOptions options;
        options.setTileSizes(tileSizesAttr);

        // Use scf.forall (Parallel Loop)
        FailureOr<scf::SCFTilingResult> tilingResult =
            tileUsingSCF(rewriter, cast<TilingInterface>(candidate.rootOp), options);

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

                // Look through shape-only operations and slices to find the actual producer
                Operation *originalProducer = producer;
                OpOperand *operandToFuse = &operand;

                // Look through extract_slice (created by tiling)
                if (auto sliceOp = dyn_cast<tensor::ExtractSliceOp>(producer))
                {
                    originalProducer = sliceOp.getSource().getDefiningOp();
                    // Still use the original operand for fusion
                }

                // Look through collapse/expand shape to find computational producer
                while (originalProducer)
                {
                    if (auto collapseOp = dyn_cast<tensor::CollapseShapeOp>(originalProducer))
                    {
                        // Move to the producer of the shape op
                        operandToFuse = &collapseOp->getOpOperand(0);
                        originalProducer = operandToFuse->get().getDefiningOp();
                        continue;
                    }
                    if (auto expandOp = dyn_cast<tensor::ExpandShapeOp>(originalProducer))
                    {
                        operandToFuse = &expandOp->getOpOperand(0);
                        originalProducer = operandToFuse->get().getDefiningOp();
                        continue;
                    }
                    break; // Not a shape op, stop looking through
                }

                if (!originalProducer || !shouldFuseProducer(originalProducer))
                    continue;

                // 2. Perform the Fusion
                // fuseProducerOfTensor pulls the producer INSIDE the loop.
                // It returns the new fused op (and potentially a new slice op).
                FailureOr<linalg::FusionInfo> fusionRes = linalg::fuseProducerOfTensor(rewriter, *operandToFuse);

                if (succeeded(fusionRes))
                {
                    // The fusion result contains the new fused producer.
                    // Add it to the worklist so WE CAN FUSE ITS PRODUCERS TOO.
                    // This gives you the recursive "Chain" fusion (Requant -> Bias -> Conv).
                    if (fusionRes->fusedProducer)
                    {
                        // Check if this producer matches a tiling strategy (e.g., Conv)
                        // If so, don't continue fusing its producers - it's a "fusion boundary"
                        // This prevents fusing a subsequent conv into the BN/ReLU of the previous conv.
                        bool isAnchorOp =
                            llvm::any_of(strategies, [&](auto &s) { return s->match(fusionRes->fusedProducer); });

                        if (!isAnchorOp)
                        {
                            opsToFuse.push_back(fusionRes->fusedProducer);
                        }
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

        std::vector<std::unique_ptr<TilingStrategy>> strategies;
        strategies.push_back(std::make_unique<ConvolutionStrategy>());
        strategies.push_back(std::make_unique<DepthwiseConvolutionStrategy>());
        strategies.push_back(std::make_unique<FullyConnectedStrategy>());
        strategies.push_back(std::make_unique<PoolingStrategy>());

        // 1. Analysis
        SmallVector<TileAndFuseCandidate> candidates = findCandidates(funcOp, strategies);

        // 2. Transformation
        for (auto &candidate : candidates)
        {
            // Find matching strategy
            TilingStrategy *matchingStrategy = nullptr;
            for (auto &s : strategies)
            {
                if (s->match(candidate.anchorOp))
                    matchingStrategy = s.get();
            }

            // Get config
            TileCost config =
                matchingStrategy->getBestTileConfig(candidate.anchorOp, candidate.rootOp, numCores, spmSize);

            // Apply
            if (config.valid)
            {
                if (failed(applyTileAndFuse(rewriter, candidate, config, strategies)))
                {
                    // In a real compiler, you might emit a warning or remark here
                    llvm::errs() << "Warning: Failed to tile and fuse candidate root operation.\n";
                    continue;
                }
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
