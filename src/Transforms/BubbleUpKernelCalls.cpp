#include "multivic/Transforms/Passes.h"

#include "multivic/Dialect/MultiVicDialect.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_BUBBLEUPKERNELCALLS
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
struct BubbleUpKernelCallsPass : public multivic::impl::BubbleUpKernelCallsBase<BubbleUpKernelCallsPass>
{
    using Base = multivic::impl::BubbleUpKernelCallsBase<BubbleUpKernelCallsPass>;
    using Base::Base;

    // Helper: Get core id if present
    std::optional<int> getCoreId(Operation *op)
    {
        if (auto attr = op->getAttrOfType<IntegerAttr>("multivic.worker_core_id"))
        {
            return attr.getInt();
        }
        if (auto attr = op->getAttrOfType<IntegerAttr>("worker_core_id"))
        {
            return attr.getInt();
        }
        return std::nullopt;
    }

    // Helper: Find the latest operation belonging to a different core.
    // Any dependency defined before this point is considered a fixed/global anchor
    // and will not be added to the moveable slice.
    Operation *findContentionPoint(func::CallOp callOp, int myCoreId)
    {
        Operation *curr = callOp->getPrevNode();
        while (curr)
        {
            std::optional<int> id = getCoreId(curr);
            // If it has an ID and it's NOT mine, it's a contention point.
            // (e.g., Core 0's Dealloc, Wait, or Call)
            if (id.has_value() && *id != myCoreId)
            {
                return curr;
            }
            curr = curr->getPrevNode();
        }
        return nullptr;
    }

    // Helper: Build the set of operations required for the kernel launch
    // (Call, Casts, Allocs, CopyIn, Address Calculation)
    llvm::SetVector<Operation *> getLaunchSlice(func::CallOp callOp, Operation *contentionPoint)
    {
        llvm::SetVector<Operation *> slice;
        SmallVector<Operation *> worklist;
        worklist.push_back(callOp);

        Block *block = callOp->getBlock();

        while (!worklist.empty())
        {
            Operation *op = worklist.pop_back_val();
            if (slice.contains(op))
                continue;

            // Safety check
            if (contentionPoint && op->isBeforeInBlock(contentionPoint))
                continue;

            slice.insert(op);

            // Add backward dependencies (Operands)
            for (Value operand : op->getOperands())
            {
                Operation *defOp = operand.getDefiningOp();
                if (!defOp || defOp->getBlock() != block)
                    continue;

                // Stop at other kernel calls or waits
                if (isa<func::CallOp>(defOp) || isa<multivic::WaitWorkerOp>(defOp))
                    continue;

                if (contentionPoint && defOp->isBeforeInBlock(contentionPoint))
                    continue;

                worklist.push_back(defOp);
            }

            // Addd Side-Dependencies (CopyIn for Allocs)
            // If we move the alloc, we must move the copy-in that fills it
            if (isa<multivic::AllocSPMOp>(op))
            {
                for (Operation *user : op->getResult(0).getUsers())
                {
                    if (auto copyInOp = dyn_cast<memref::CopyOp>(user))
                    {
                        if (copyInOp.getTarget() == op->getResult(0))
                        {
                            worklist.push_back(copyInOp);

                            if (auto srcOp = copyInOp.getSource().getDefiningOp())
                            {
                                if (srcOp->getBlock() == block)
                                {
                                    if (!contentionPoint || !srcOp->isBeforeInBlock(contentionPoint))
                                        worklist.push_back(srcOp);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Sort slice by order in block to maintain dominance order when moving
        llvm::SetVector<Operation *> sortedSlice;
        for (Operation &op : *block)
        {
            if (slice.contains(&op))
            {
                sortedSlice.insert(&op);
            }
        }

        return sortedSlice;
    }

    void runOnOperation() override
    {
        func::FuncOp func = getOperation();

        for (Block &block : func.getBody())
        {
            // Find all kernel calls
            SmallVector<func::CallOp> kernelCalls;
            for (Operation &op : block)
            {
                if (auto callOp = dyn_cast<func::CallOp>(op))
                {
                    if (callOp->hasAttr("multivic.worker_core_id"))
                    {
                        kernelCalls.push_back(callOp);
                    }
                }
            }

            // Process kernel calls in reverse order so that later calls can bubble up
            // and leapfrog earlier calls, creating consistent ordering across all batches
            for (auto it = kernelCalls.rbegin(); it != kernelCalls.rend(); ++it)
            {
                func::CallOp callOp = *it;
                std::optional<int> coreId = getCoreId(callOp);
                if (!coreId.has_value())
                {
                    llvm::errs() << "Warning: Kernel call without core id, skipping bubble up.\n";
                    continue;
                }

                Operation *contentionPoint = findContentionPoint(callOp, *coreId);

                llvm::SetVector<Operation *> launchSlice = getLaunchSlice(callOp, contentionPoint);
                if (launchSlice.empty())
                {
                    llvm::errs() << "Warning: Empty launch slice for kernel call.\n";
                    continue;
                }

                Operation *firstOpInSlice = launchSlice.front();

                // Scan backwards to find the bubble limit
                // We move before the targetOp
                Operation *targetOp = firstOpInSlice;

                Operation *scan = firstOpInSlice->getPrevNode();
                while (scan)
                {
                    // Constraint A: SSA dominance
                    bool isDependency = false;
                    for (Operation *sliceOp : launchSlice)
                    {
                        for (Value operand : sliceOp->getOperands())
                        {
                            if (operand.getDefiningOp() == scan)
                            {
                                isDependency = true;
                                break;
                            }
                        }
                        if (isDependency)
                            break;
                    }
                    if (isDependency)
                        break;

                    // Constraint B: Core id serialization: Can not move past wait/dealloc/copyout for the same core
                    if (auto scanCoreId = getCoreId(scan))
                    {
                        if (*scanCoreId == *coreId)
                            break;
                    }

                    targetOp = scan;
                    scan = scan->getPrevNode();
                }

                // Move the launch slice before the target op
                if (targetOp != firstOpInSlice)
                {
                    for (Operation *sliceOp : launchSlice)
                    {
                        sliceOp->moveBefore(targetOp);
                    }
                }
            }
        }
    }
};
} // namespace

namespace mlir::multivic
{
std::unique_ptr<Pass> createBubbleUpKernelCallsPass()
{
    return std::make_unique<BubbleUpKernelCallsPass>();
}
} // namespace mlir::multivic
