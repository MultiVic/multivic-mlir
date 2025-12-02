#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/StringSet.h"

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

        // Snapshot and classify operations
        std::vector<func::FuncOp> workerKernels;
        std::vector<memref::GlobalOp> globalOps;
        std::vector<Operation *> hostOps;

        for (Operation &op : topModule.getBody()->getOperations())
        {
            if (auto funcOp = dyn_cast<func::FuncOp>(&op))
            {
                if (funcOp->hasAttr("multivic.worker_kernel"))
                {
                    workerKernels.push_back(funcOp);
                    continue;
                }
            }

            if (auto globalOp = dyn_cast<memref::GlobalOp>(&op))
            {
                globalOps.push_back(globalOp);
                continue;
            }

            if (!op.hasTrait<OpTrait::IsTerminator>())
            {
                hostOps.push_back(&op);
            }
        }

        // Analyze worker dependencies
        llvm::StringSet<> workerGlobalNames;
        for (func::FuncOp kernel : workerKernels)
        {
            kernel.walk([&](memref::GetGlobalOp globalGetOp) {
                workerGlobalNames.insert(globalGetOp.getNameAttr().getValue());
            });
        }

        // Analyze host dependencies
        llvm::StringSet<> hostGlobalNames;
        for (Operation *hostOp : hostOps)
        {
            hostOp->walk(
                [&](memref::GetGlobalOp globalGetOp) { hostGlobalNames.insert(globalGetOp.getNameAttr().getValue()); });
        }

        // Create host and worker modules
        auto hostMod = builder.create<ModuleOp>(topModule.getLoc(), "management_domain");
        auto workerMod = builder.create<ModuleOp>(topModule.getLoc(), "worker_domain");

        // Move globals to the appropriate module
        for (memref::GlobalOp globalOp : globalOps)
        {
            StringRef name = globalOp.getSymName();
            bool usedByWorker = workerGlobalNames.contains(name);
            bool usedByHost = hostGlobalNames.contains(name);

            if (usedByWorker && usedByHost)
            {
                // Shared global -> clone to worker, move original to host
                OpBuilder workerBuilder(workerMod.getBodyRegion());
                workerBuilder.insert(globalOp.clone());

                globalOp->moveBefore(hostMod.getBody(), hostMod.getBody()->end());
            }
            else if (usedByWorker)
            {
                // Worker-only global -> move to worker module
                globalOp->moveBefore(workerMod.getBody(), workerMod.getBody()->end());
            }
            else
            {
                // Host-only global (or unused)-> move to host module
                globalOp->moveBefore(hostMod.getBody(), hostMod.getBody()->end());
            }
        }

        // Move worker kernels to the worker module and create stubs in the host module
        for (func::FuncOp kernel : workerKernels)
        {
            kernel->moveBefore(workerMod.getBody(), workerMod.getBody()->end());

            OpBuilder hostBuilder(hostMod.getBodyRegion());
            auto kernelStub = kernel.clone();
            kernelStub.eraseBody();
            kernelStub.setVisibility(SymbolTable::Visibility::Private);
            kernelStub->removeAttr("multivic.worker_kernel");
            kernelStub->setAttr("multivic.kernel_stub", hostBuilder.getUnitAttr());

            hostBuilder.insert(kernelStub);
        }

        // Move remaining host operations to the host module
        for (Operation *hostOp : hostOps)
        {
            hostOp->moveBefore(hostMod.getBody(), hostMod.getBody()->end());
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
