#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_REMOVEREDUNDANTCOPIES
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
// Helper to look through CastOps to find the underlying AllocOp
Value getUnderlyingObject(Value value)
{
    while (auto castOp = value.getDefiningOp<memref::CastOp>())
    {
        value = castOp.getSource();
    }
    return value;
}

struct ForwardCopyPattern : public OpRewritePattern<memref::CopyOp>
{
    using OpRewritePattern<memref::CopyOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(memref::CopyOp copyOutOp, PatternRewriter &rewriter) const override
    {
        // This pattern rewrites copies A -> temp -> B into A -> B, if temp is not used
        // Match with the second copy temp -> B
        Value intermediate = copyOutOp.getSource();
        Value finalDest = copyOutOp.getTarget();

        Value underlyingAlloc = getUnderlyingObject(intermediate);
        auto allocOp = underlyingAlloc.getDefiningOp<memref::AllocOp>();

        if (!allocOp)
            // Temp is not allocated locally, can not be eliminated safely
            return failure();

        // Find the corresponding copy A -> temp
        memref::CopyOp copyInOp = nullptr;

        for (Operation *user : underlyingAlloc.getUsers())
        {
            if (auto copy = dyn_cast<memref::CopyOp>(user))
            {
                // Direct copy into alloc
                if (copy.getTarget() == underlyingAlloc)
                {
                    copyInOp = copy;
                    break;
                }
            }

            if (auto castOp = dyn_cast<memref::CastOp>(user))
            {
                // Copy into casted alloc
                for (Operation *castUser : castOp.getResult().getUsers())
                {
                    if (auto op = dyn_cast<memref::CopyOp>(castUser))
                    {
                        if (op.getTarget() == castOp.getResult())
                        {
                            copyInOp = op;
                            break;
                        }
                    }
                }
            }
            if (copyInOp)
                break;
        }

        if (!copyInOp)
            // No matching copy found
            return failure();

        // Ensure temp is not used for anything else
        for (Operation *user : underlyingAlloc.getUsers())
        {
            if (isa<memref::DeallocOp>(user))
                continue;
            if (isa<memref::CastOp>(user))
            {
                for (auto cu : user->getResults()[0].getUsers())
                {
                    if (cu != copyOutOp && cu != copyInOp)
                        return failure();
                }
                continue;
            }
            if (user != copyOutOp && user != copyInOp)
                return failure();
        }

        // Check if B already exists at the location of A->temp copy
        // BlockArguments always dominate everything in the block, operations need a check
        if (auto finalDestOp = finalDest.getDefiningOp())
        {
            DominanceInfo domInfo(finalDestOp->getParentOp());
            if (!domInfo.properlyDominates(finalDestOp, copyInOp))
            {
                // The final destination is not dominated by the first copy
                return failure();
            }
            // Note: BlockArguments don't have a definingOp, but they naturally dominate
            // instructions in the block, so we skip the check for them.
        }

        // Forward the copy from A -> B
        Value newTarget = finalDest;

        if (copyInOp.getSource().getType() != finalDest.getType())
        {
            // Types do not match, need to insert a cast
            rewriter.setInsertionPoint(copyInOp);
            newTarget = rewriter.create<memref::CastOp>(copyOutOp.getLoc(), intermediate.getType(), finalDest);
        }

        rewriter.modifyOpInPlace(copyOutOp, [&]() { copyInOp.setOperand(1, newTarget); });

        // Cleanup
        rewriter.eraseOp(copyOutOp);

        return success();
    }
};

struct RemoveRedundantCopiesPass : public multivic::impl::RemoveRedundantCopiesBase<RemoveRedundantCopiesPass>
{

    using Base = multivic::impl::RemoveRedundantCopiesBase<RemoveRedundantCopiesPass>;

    // Inherit constructors from the base class
    using Base::Base;

    void runOnOperation() override
    {
        MLIRContext *context = &getContext();
        RewritePatternSet patterns(context);

        patterns.add<ForwardCopyPattern>(context);

        if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
        {
            signalPassFailure();
        }
    }
};
} // anonymous namespace

namespace mlir::multivic
{
std::unique_ptr<Pass> createRemoveRedundantCopiesPass()
{
    return std::make_unique<RemoveRedundantCopiesPass>();
}
} // namespace mlir::multivic
