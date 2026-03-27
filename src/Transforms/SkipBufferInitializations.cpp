#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_SKIPBUFFERINITIALIZATIONS
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;
using namespace mlir::linalg;

namespace
{
struct SkipBufferInitializationsPass
    : public multivic::impl::SkipBufferInitializationsBase<SkipBufferInitializationsPass>
{
    using Base = multivic::impl::SkipBufferInitializationsBase<SkipBufferInitializationsPass>;
    using Base::Base;

    void runOnOperation() override
    {
        func::FuncOp funcOp = getOperation();

        // Skip worker kernel functions - only remove initializations in management core
        if (funcOp->hasAttr("multivic.worker_kernel"))
        {
            return;
        }

        // Collect all linalg.fill and linalg.map operations to remove
        SmallVector<Operation *> opsToRemove;

        funcOp.walk([&](Operation *op) {
            if (isa<FillOp>(op) || isa<MapOp>(op))
            {
                opsToRemove.push_back(op);
            }
        });

        // Remove the operations
        for (Operation *op : opsToRemove)
        {
            op->erase();
        }
    }
};
} // namespace

namespace mlir::multivic
{
std::unique_ptr<Pass> createSkipBufferInitializationsPass()
{
    return std::make_unique<SkipBufferInitializationsPass>();
}
} // namespace mlir::multivic
