#include "multivic/Dialect/MultiVicDialect.h"
#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "llvm/ADT/StringRef.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_MARKWORKERCORECOMPUTATIONS
#define GEN_PASS_DEF_OUTLINEWORKERCORECOMPUTATIONS
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
struct MarkWorkerCoreComputationsPass
    : public multivic::impl::MarkWorkerCoreComputationsBase<MarkWorkerCoreComputationsPass>
{
    using Base = multivic::impl::MarkWorkerCoreComputationsBase<MarkWorkerCoreComputationsPass>;
    using Base::Base;

    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        OpBuilder builder(&getContext());

        constexpr llvm::StringLiteral targetAttrName = multivic::TargetAttr::name;

        // Traverse all operations in the function
        func.walk([&](linalg::LinalgOp linalgOp) {
            // Lambda will be called for each Linalg operation
            // Here we mark the operation with an attribute
            auto targetAttr = multivic::TargetAttr::get(builder.getContext(), multivic::Target::WorkerCore);
            linalgOp->setAttr(targetAttrName, targetAttr);
        });
    }
};

struct OutlineWorkerCoreComputationsPass
    : public multivic::impl::OutlineWorkerCoreComputationsBase<OutlineWorkerCoreComputationsPass>
{
    using Base = multivic::impl::OutlineWorkerCoreComputationsBase<OutlineWorkerCoreComputationsPass>;
    using Base::Base;

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        MLIRContext *context = &getContext();

        constexpr llvm::StringLiteral targetAttrName = multivic::TargetAttr::name;

        // Find all operations marked with the "multivic.target" attribute set to "worker_core"
        std::vector<Operation *> workerCoreOps;
        module.walk([&](Operation *op) {
            auto targetAttr = op->getAttrOfType<multivic::TargetAttr>(targetAttrName);
            if (targetAttr && targetAttr.getValue() == multivic::Target::WorkerCore)
            {
                workerCoreOps.push_back(op);
            }
        });

        int kernelCounter = 0;
        // Process the marked operations
        for (Operation *op : workerCoreOps)
        {
            OpBuilder hostBuilder(op);

            // Save location and operands of the original operation
            Location loc = op->getLoc();
            auto operands = llvm::to_vector<4>(op->getOperands());
            func::FuncOp parentFunc = op->getParentOfType<func::FuncOp>();

            if (!parentFunc)
            {
                op->emitError("Operation is not inside a function, can not be outlined.");
                continue;
            }

            // Create a new function to contain the outlined operation
            auto kernelFuncType = FunctionType::get(context, op->getOperandTypes(), op->getResultTypes());
            std::string kernelFuncName =
                (parentFunc.getName() + "_worker_kernel_" + std::to_string(kernelCounter++)).str();

            OpBuilder moduleBuilder(parentFunc);
            auto kernelFunc = moduleBuilder.create<func::FuncOp>(loc, kernelFuncName, kernelFuncType);

            // Add attribute to the kernel function, to find it with later passes
            kernelFunc->setAttr("multivic.worker_kernel", hostBuilder.getUnitAttr());

            // In the host function, replace the original operation with a call to the new kernel function
            auto callOp = hostBuilder.create<func::CallOp>(loc, kernelFunc, operands);
            op->replaceAllUsesWith(callOp);

            // Move the operation into the new function
            Block *entryBlock = kernelFunc.addEntryBlock();
            OpBuilder kernelBuilder = OpBuilder::atBlockEnd(entryBlock);

            // Move the operation into the new function's entry block
            op->moveBefore(entryBlock, kernelBuilder.getInsertionPoint());

            // Operands are now the arguments of the kernel entry block
            op->setOperands(kernelFunc.getArguments());

            // Add return statement to the kernel function
            kernelBuilder.create<func::ReturnOp>(loc, op->getResults());
        }
    }
};
} // anonymous namespace

namespace mlir
{
namespace multivic
{

std::unique_ptr<Pass> createMarkWorkerCoreComputationsPass()
{
    return std::make_unique<MarkWorkerCoreComputationsPass>();
}

std::unique_ptr<Pass> createOutlineWorkerCoreComputationsPass()
{
    return std::make_unique<OutlineWorkerCoreComputationsPass>();
}

} // namespace multivic
} // namespace mlir
