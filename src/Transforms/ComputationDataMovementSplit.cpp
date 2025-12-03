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

            linalg::LinalgOp linalgOp = op->getParentOfType<linalg::LinalgOp>();

            // Save location and parent function of the original operation
            Location loc = op->getLoc();
            func::FuncOp parentFunc = op->getParentOfType<func::FuncOp>();

            if (!parentFunc)
            {
                op->emitError("Operation is not inside a function, can not be outlined.");
                continue;
            }

            // Identify all dependencies (operands + implicit captures)
            llvm::SetVector<Value> dependencies;

            // Exlicit operands
            for (Value v : op->getOperands())
            {
                dependencies.insert(v);
            }

            // Implicit captures (values used inside the region, but defined outside)
            op->walk([&](Operation *nestedOp) {
                for (Value v : nestedOp->getOperands())
                {
                    Operation *defOp = v.getDefiningOp();
                    bool isDefinedOutside = false;
                    if (defOp)
                    {
                        // If defined by an op, check if that op is an ancestor of the outlining op
                        // If NOT ancestor, it's outside.
                        if (!op->isAncestor(defOp))
                        {
                            isDefinedOutside = true;
                        }
                    }
                    else
                    {
                        // It's a block argument. Check if it belongs to a block outside.
                        // (e.g. function argument of the parent func)
                        Region *region = v.getParentRegion();
                        if (region && !op->getParentRegion()->isAncestor(region))
                        {
                            isDefinedOutside = true;
                        }
                        else if (isa<BlockArgument>(v) && v.getParentBlock()->getParentOp() == parentFunc)
                        {
                            // Specifically check parent function args
                            isDefinedOutside = true;
                        }
                    }
                    if (isDefinedOutside)
                    {
                        dependencies.insert(v);
                    }
                }
            });

            // Classify dependencies
            SmallVector<Value> dynamicOperands; // Passed as function arguments
            SmallVector<Type> kernelArgTypes;

            for (Value dep : dependencies)
            {
                Operation *defOp = dep.getDefiningOp();

                // Only use non-trivial dependencies as function arguments
                // TODO Same check is used below when mapping to kernel args, refactor
                bool isCloneable = false;
                if (defOp)
                {
                    // Dependency is considered trivial, when constant, empty tensor, or splat tensor
                    isCloneable =
                        isa<arith::ConstantOp>(defOp) || isa<tensor::EmptyOp>(defOp) || isa<tensor::SplatOp>(defOp);
                }

                if (!isCloneable)
                {
                    dynamicOperands.push_back(dep);
                    kernelArgTypes.push_back(dep.getType());
                }
            }

            // Create a new function to contain the outlined operation
            auto kernelFuncType = FunctionType::get(context, kernelArgTypes, op->getResultTypes());
            std::string kernelFuncName =
                (parentFunc.getName() + "_worker_kernel_" + std::to_string(kernelCounter++)).str();

            OpBuilder moduleBuilder(parentFunc);
            auto kernelFunc = moduleBuilder.create<func::FuncOp>(loc, kernelFuncName, kernelFuncType);

            // Add attribute to the kernel function, to find it with later passes
            kernelFunc->setAttr("multivic.worker_kernel", hostBuilder.getUnitAttr());
            kernelFunc->setAttr("llvm.bareptr", hostBuilder.getUnitAttr());

            // -- Annotate the arguments with their access mode --
            SmallVector<Attribute> argAttrs;

            for (Value dep : dynamicOperands)
            {
                StringRef accessMode = "read"; // Default

                if (linalgOp)
                {
                    // Check if it's in the 'outs' (inits) list
                    if (llvm::is_contained(linalgOp.getDpsInits(), dep))
                    {
                        accessMode = "read_write";
                        // Note: It's technically Read-Write because linalg might accumulate
                        // into it. If we wanted strictly "write_only", we'd check if
                        // the block argument is used, but "read_write" is safe for now.
                    }
                }

                // Create the attribute { multivic.access = "..." }
                NamedAttribute attr =
                    NamedAttribute(StringAttr::get(context, "multivic.access"), StringAttr::get(context, accessMode));
                argAttrs.push_back(DictionaryAttr::get(context, {attr}));
            }

            kernelFunc.setAllArgAttrs(argAttrs);

            // In the host function, replace the original operation with a call to the new kernel function
            auto callOp = hostBuilder.create<func::CallOp>(loc, kernelFunc, dynamicOperands);
            op->replaceAllUsesWith(callOp);

            // Move the operation into the new function
            Block *entryBlock = kernelFunc.addEntryBlock();
            OpBuilder kernelBuilder = OpBuilder::atBlockEnd(entryBlock);

            // Map dependencies from original values to kernel function arguments or copy constants
            IRMapping mapper;
            int blockArgIndex = 0;

            for (Value dep : dependencies)
            {
                Operation *defOp = dep.getDefiningOp();
                // Repeat check
                bool isCloneable = false;
                if (defOp)
                {
                    isCloneable =
                        isa<arith::ConstantOp>(defOp) || isa<tensor::EmptyOp>(defOp) || isa<tensor::SplatOp>(defOp);
                }

                if (isCloneable)
                {
                    // Clone the constant into the kernel
                    Operation *clonedConst = kernelBuilder.clone(*defOp);
                    mapper.map(dep, clonedConst->getResult(0));
                }
                else
                {
                    // Map to block argument
                    mapper.map(dep, entryBlock->getArgument(blockArgIndex++));
                }
            }

            // Clone and erase the original operation
            Operation *newOp = kernelBuilder.clone(*op, mapper);
            kernelBuilder.create<func::ReturnOp>(loc, newOp->getResults());
            op->erase();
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
