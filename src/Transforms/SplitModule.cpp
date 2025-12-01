#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace mlir::multivic
{
#define GEN_PASS_DEF_SPLITMODULE
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

namespace
{
struct SplitModulePass : public multivic::impl::SplitModuleBase<SplitModulePass>
{
    using Base = multivic::impl::SplitModuleBase<SplitModulePass>;
    using Base::Base;

    void runOnOperation() override
    {
        ModuleOp topModule = getOperation();
        OpBuilder builder(topModule.getBodyRegion());

        // Snapshot all the operations in the top-level module, before creating the new modules
        std::vector<Operation *> opsToProcess;
        for (Operation &op : topModule.getBody()->getOperations())
        {
            opsToProcess.push_back(&op);
        }

        // Create host and worker modules
        auto hostMod = builder.create<ModuleOp>(topModule.getLoc(), "management_domain");
        auto workerMod = builder.create<ModuleOp>(topModule.getLoc(), "worker_domain");

        // Process and move operations
        for (Operation *op : opsToProcess)
        {
            // If worker kernel
            if (auto funcOp = dyn_cast<func::FuncOp>(op))
            {
                if (funcOp->hasAttr("multivic.worker_kernel"))
                {
                    // Move to worker module
                    funcOp->moveBefore(workerMod.getBody(), workerMod.getBody()->end());

                    // Create a stub in the host module
                    OpBuilder hostBuilder(hostMod.getBodyRegion());
                    auto stubFunc = funcOp.clone();
                    stubFunc.eraseBody(); // Make it a declaration
                    stubFunc.setVisibility(SymbolTable::Visibility::Private);
                    stubFunc->removeAttr("multivic.worker_kernel");
                    stubFunc->setAttr("multivic.kernel_stub", builder.getUnitAttr());

                    hostBuilder.insert(stubFunc);
                    continue;
                }
            }

            // Otherwise, move to host module, don't move the ModuleTerminator
            if (!op->hasTrait<OpTrait::IsTerminator>())
            {
                op->moveBefore(hostMod.getBody(), hostMod.getBody()->end());
            }
        }
    }
};
} // anonymous namespace

namespace mlir::multivic
{
std::unique_ptr<Pass> createSplitModulePass()
{
    return std::make_unique<SplitModulePass>();
}
} // namespace mlir::multivic
