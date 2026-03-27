#include "multivic/Dialect/MultiVicDialect.h"
#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_LINEARIZEANDUNROLLLOOPS
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
struct LinearizeAndUnrollLoopsPass : public multivic::impl::LinearizeAndUnrollLoopsBase<LinearizeAndUnrollLoopsPass>
{
    using Base = multivic::impl::LinearizeAndUnrollLoopsBase<LinearizeAndUnrollLoopsPass>;
    using Base::Base;

    // ============================================================================
    // Helper: Check for Marked Kernel Calls
    // ============================================================================
    bool containsMarkedWorkerCall(scf::ForOp forOp, const DenseSet<StringRef> &workerFuncNames)
    {
        auto walkResult = forOp.walk([&](func::CallOp callOp) {
            StringRef callee = callOp.getCallee();
            if (workerFuncNames.contains(callee))
            {
                return WalkResult::interrupt();
            }
            return WalkResult::advance();
        });
        return walkResult.wasInterrupted();
    }

    void runOnOperation() override
    {
        ModuleOp module = getOperation();

        // 1. Identification Phase: Find all functions marked as "worker_kernel"
        // ---------------------------------------------------------------------
        DenseSet<StringRef> workerFuncNames;
        module.walk([&](func::FuncOp funcOp) {
            if (funcOp->hasAttr("multivic.worker_kernel"))
            {
                workerFuncNames.insert(funcOp.getSymName());
            }
        });

        if (workerFuncNames.empty())
        {
            return; // Nothing to do
        }

        // 2. Unrolling Phase: Flatten loops calling these kernels
        // ---------------------------------------------------------------------
        bool changed = true;
        while (changed)
        {
            changed = false;
            SmallVector<scf::ForOp> loopsToUnroll;

            module.walk([&](scf::ForOp forOp) {
                if (containsMarkedWorkerCall(forOp, workerFuncNames))
                {
                    loopsToUnroll.push_back(forOp);
                }
            });

            for (scf::ForOp forOp : loopsToUnroll)
            {
                if (succeeded(loopUnrollFull(forOp)))
                {
                    changed = true;
                    break; // Restart walk after mutation
                }
            }
        }

        // 3. Assign IDs
        int currentCoreId = 0;
        int maxCores = this->numCores;

        module.walk([&](func::CallOp callOp) {
            StringRef callee = callOp.getCallee();
            if (workerFuncNames.contains(callee))
            {
                int assignedId = currentCoreId;
                if (maxCores > 0)
                    assignedId = currentCoreId % maxCores;

                callOp->setAttr("multivic.worker_core_id",
                                IntegerAttr::get(IntegerType::get(module.getContext(), 32), assignedId));
                currentCoreId++;
            }
        });
    }
};
} // namespace

std::unique_ptr<Pass> mlir::multivic::createLinearizeAndUnrollLoopsPass()
{
    return std::make_unique<LinearizeAndUnrollLoopsPass>();
}
