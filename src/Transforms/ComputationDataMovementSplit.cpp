#include "mvm/Transforms/ComputationDataMovementSplit.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"

using namespace mlir;

namespace
{
struct MarkWorkerCoreComputationsPass : public PassWrapper<MarkWorkerCoreComputationsPass, OperationPass<func::FuncOp>>
{
    StringRef getArgument() const override
    {
        return "mark-worker-core-computations";
    }
    StringRef getDescription() const override
    {
        return "Mark Linalg ops that should run on the worker cores.";
    }

    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        OpBuilder builder(&getContext());

        // Traverse all operations in the function
        func.walk([&](linalg::LinalgOp linalgOp) {
            // Lambda will be called for each Linalg operation
            // Here we mark the operation with an attribute
            linalgOp->setAttr("multivic.target", builder.getStringAttr("worker_core"));
        });
    }
};
} // anonymous namespace

namespace mlir
{
namespace mvm
{

std::unique_ptr<Pass> createMarkWorkerCoreComputationsPass()
{
    return std::make_unique<MarkWorkerCoreComputationsPass>();
}

} // namespace mvm
} // namespace mlir
