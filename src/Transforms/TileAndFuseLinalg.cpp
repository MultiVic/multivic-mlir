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

struct TileAndFuseCandidate
{
    linalg::LinalgOp rootOp;   // The op to TILE (e.g., Requant)
    linalg::LinalgOp anchorOp; // The op that is the source of the chain (e.g., Conv)
};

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

    LogicalResult applyTileAndFuse(RewriterBase &rewriter, TileAndFuseCandidate candidate)
    {
        // A. Tile the Root (Reverse Tiling)
        // ---------------------------------------------------------
        // Define tile sizes. In production, these should be derived from the 'anchorOp'
        // or passed as pass options.
        SmallVector<OpFoldResult> tileSizes;
        tileSizes.push_back(rewriter.getIndexAttr(1));        // N
        tileSizes.push_back(rewriter.getIndexAttr(1));        // H
        tileSizes.push_back(rewriter.getIndexAttr(tileSize)); // W (Spatial Tiling)
        tileSizes.push_back(rewriter.getIndexAttr(tileSize)); // C

        scf::SCFTilingOptions options;
        options.setTileSizes(tileSizes);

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

        // llvm::outs() << "Found " << candidates.size() << " root operations as candidates for fusion chains.\n";
        // if (candidates.size() > 0)
        // {
        //     for (auto &cand : candidates)
        //     {
        //         if (auto rootGeneric = dyn_cast<linalg::GenericOp>(cand.rootOp.getOperation()))
        //         {
        //             llvm::outs() << "Root linalg.generic:\n";
        //             rootGeneric->print(llvm::outs(), OpPrintingFlags().useLocalScope());
        //             llvm::outs() << "\n";
        //         }
        //         if (auto anchorGeneric = dyn_cast<linalg::GenericOp>(cand.anchorOp.getOperation()))
        //         {
        //             llvm::outs() << "Anchor linalg.generic:\n";
        //             anchorGeneric->print(llvm::outs(), OpPrintingFlags().useLocalScope());
        //             llvm::outs() << "\n";
        //         }
        //     }
        // }

        // 2. Transformation
        // Iterate backwards or carefully to avoid invalidating iterators
        for (auto &candidate : candidates)
        {
            if (failed(applyTileAndFuse(rewriter, candidate)))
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
