#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_HOISTTENSORALLOCATIONS
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
struct HoistTensorAllocationsPass : public multivic::impl::HoistTensorAllocationsBase<HoistTensorAllocationsPass>
{
    using Base = multivic::impl::HoistTensorAllocationsBase<HoistTensorAllocationsPass>;
    using Base::Base;

    void runOnOperation() override
    {
        func::FuncOp func = getOperation();

        for (Block &block : func.getBody())
        {
            // Gather ops to move
            SmallVector<Operation *> opsToHoist;
            for (Operation &op : block)
            {
                if (isa<tensor::EmptyOp>(op) || isa<arith::ConstantOp>(op))
                {
                    opsToHoist.push_back(&op);
                }
            }

            for (Operation *op : opsToHoist)
            {
                Operation *insertionPoint = nullptr;

                // Check all operands to find the latest dependency
                for (Value operand : op->getOperands())
                {
                    Operation *defOp = operand.getDefiningOp();

                    if (!defOp || defOp->getBlock() != &block)
                    {
                        continue;
                    }

                    if (!insertionPoint || defOp->isBeforeInBlock(insertionPoint))
                    {
                        insertionPoint = defOp;
                    }
                }

                if (insertionPoint)
                {
                    // Move the op immediately after the latest dependency
                    op->moveAfter(insertionPoint);
                }
                else
                {
                    // No local dependency: Move to the top of the block
                    op->moveBefore(&block, block.begin());
                }
            }
        }
    }
};

} // anonymous namespace

namespace mlir::multivic
{
std::unique_ptr<Pass> createHoistTensorAllocationsPass()
{
    return std::make_unique<HoistTensorAllocationsPass>();
}
} // namespace mlir::multivic
