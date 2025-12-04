#include "multivic/Transforms/Passes.h"

#include "multivic/Dialect/MultiVicDialect.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_ASSIGNKERNELIDS
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
struct AssignKernelIDsPass : public multivic::impl::AssignKernelIDsBase<AssignKernelIDsPass>
{
    using Base = multivic::impl::AssignKernelIDsBase<AssignKernelIDsPass>;
    using Base::Base;

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        SymbolTable symbolTable(module);
        uint32_t idCounter = 0;

        module.walk([&](func::FuncOp funcOp) {
            // Check if the function has the worker_kernel attribute
            if (funcOp->hasAttr("multivic.worker_kernel"))
            {
                // Assign a unique kernel ID
                IntegerAttr idAttr = IntegerAttr::get(IntegerType::get(&getContext(), 32), idCounter++);
                funcOp->setAttr("multivic.kernel_id", idAttr);

                // Assign it also to all calls
                auto uses = symbolTable.getSymbolUses(funcOp, module);
                if (uses)
                {
                    for (auto &use : *uses)
                    {
                        if (auto callOp = dyn_cast<func::CallOp>(use.getUser()))
                        {
                            callOp->setAttr("multivic.kernel_id", idAttr);
                        }
                    }
                }
            }
        });
    }
};
} // namespace

namespace mlir::multivic
{
std::unique_ptr<Pass> createAssignKernelIDsPass()
{
    return std::make_unique<AssignKernelIDsPass>();
}
} // namespace mlir::multivic
