#include "multivic/Dialect/MultiVicDialect.h"
#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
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
struct OutlineWorkerCoreComputationsPass
    : public multivic::impl::OutlineWorkerCoreComputationsBase<OutlineWorkerCoreComputationsPass>
{
    using Base = multivic::impl::OutlineWorkerCoreComputationsBase<OutlineWorkerCoreComputationsPass>;
    using Base::Base;

    // Determine if an operation is a compute operation that should be moved to the worker core.
    // TODO
    bool isComputeOp(Operation *op)
    {
        // 1. Linalg Ops are always compute
        if (isa<linalg::LinalgDialect>(op->getDialect()))
            return true;

        // 2. Arith/Math Ops: Only if they operate on Tensors or Floats.
        if (isa<arith::ArithDialect, math::MathDialect>(op->getDialect()))
        {
            if (isa<arith::ConstantOp>(op))
                return false;

            // Check results
            for (Type t : op->getResultTypes())
            {
                if (isa<TensorType>(t) || isa<FloatType>(t))
                    return true;
                // Exclude Index, Integer (i32, i64, i1), etc.
            }

            return false;
        }

        // 3. Tensor.empty is used as init accumulator for linalg
        if (isa<tensor::EmptyOp>(op))
            return false;

        return false;
    }

    void extractKernelsFromLoop(scf::ForallOp forallOp, ModuleOp module, SymbolTable &symbolTable)
    {
        Block *body = forallOp.getBody();

        // 1. Identify Clusters of Compute Ops
        // We use a SetVector to maintain topological order
        llvm::SetVector<Operation *> computeCluster;

        for (Operation &op : *body)
        {
            if (isComputeOp(&op))
            {
                computeCluster.insert(&op);
            }
        }

        if (computeCluster.empty())
            return;

        // TODO In a generic pass, you might split this cluster into multiple if they aren't connected.
        // For this implementation, we treat the contiguous block of compute ops as one kernel.
        // (A more advanced graph analysis could find connected components here).

        createKernelFunction(forallOp, computeCluster, module, symbolTable);
    }

    void createKernelFunction(scf::ForallOp loop, llvm::SetVector<Operation *> &ops, ModuleOp module,
                              SymbolTable &symbolTable)
    {
        OpBuilder builder(module.getContext());
        Block *loopBody = loop.getBody();

        // Determine Inputs and Outputs of the cluster
        llvm::SetVector<Value> inputs;
        llvm::SetVector<Value> outputs;

        for (Operation *op : ops)
        {
            // Inputs: Operands defined OUTSIDE the cluster
            for (Value operand : op->getOperands())
            {
                bool definedInCluster = false;
                if (Operation *defOp = operand.getDefiningOp())
                {
                    if (ops.count(defOp))
                        definedInCluster = true;
                }
                // Note: Block arguments of the loop are considered "defined outside"
                if (!definedInCluster && !inputs.count(operand))
                {
                    inputs.insert(operand);
                }
            }

            // Outputs: Results used OUTSIDE the cluster
            for (Value result : op->getResults())
            {
                for (Operation *user : result.getUsers())
                {
                    if (!ops.count(user))
                    {
                        outputs.insert(result);
                        break; // Only need to add once
                    }
                }
            }
        }

        // Create Function Type
        SmallVector<Type> inputTypes, outputTypes;
        for (Value v : inputs)
            inputTypes.push_back(v.getType());
        for (Value v : outputs)
            outputTypes.push_back(v.getType());

        static unsigned kernelCounter = 0;
        func::FuncOp parentFunc = loop->getParentOfType<func::FuncOp>();
        std::string kernelName =
            parentFunc.getSymName().str() + "_kernel_" + std::to_string(kernelCounter++);

        FunctionType funcType = builder.getFunctionType(inputTypes, outputTypes);
        func::FuncOp kernelFunc = builder.create<func::FuncOp>(loop.getLoc(), kernelName, funcType);
        kernelFunc.setPrivate();
        kernelFunc->setAttr("multivic.worker_kernel", builder.getUnitAttr());
        symbolTable.insert(kernelFunc);

        // Iterate over inputs to see if they come from an empty tensor slice
        for (auto [argIdx, value] : llvm::enumerate(inputs))
        {
            bool isScratchpad = false;

            // Check if defined by ExtractSlice
            if (auto sliceOp = value.getDefiningOp<tensor::ExtractSliceOp>())
            {
                // Check if the source of the slice is tensor.empty
                if (sliceOp.getSource().getDefiningOp<tensor::EmptyOp>())
                {
                    isScratchpad = true;
                }
            }

            // Also check direct usage of tensor.empty (if not sliced)
            if (value.getDefiningOp<tensor::EmptyOp>())
            {
                isScratchpad = true;
            }

            if (isScratchpad)
            {
                // Add a Unit Attribute to mark this argument
                kernelFunc.setArgAttr(argIdx, "multivic.access", builder.getStringAttr("temp_var"));
            }
        }

        // Move Ops to Kernel Body
        Block *entryBlock = kernelFunc.addEntryBlock();
        IRMapping mapping;

        // Map external inputs to function arguments
        for (auto [argIdx, value] : llvm::enumerate(inputs))
        {
            mapping.map(value, entryBlock->getArgument(argIdx));
        }

        builder.setInsertionPointToStart(entryBlock);

        for (Operation *op : ops)
        {
            builder.clone(*op, mapping);
        }

        // Return the mapped results
        SmallVector<Value> returnValues;
        for (Value v : outputs)
        {
            returnValues.push_back(mapping.lookup(v));
        }
        builder.create<func::ReturnOp>(loop.getLoc(), returnValues);

        // Determine Safe Insertion Point for the Call
        // The call must be AFTER all inputs are defined.
        Operation *latestInputDef = nullptr;

        for (Value inp : inputs)
        {
            if (Operation *def = inp.getDefiningOp())
            {
                // Only care if the definition is inside the loop body we are transforming
                if (def->getBlock() == loopBody)
                {
                    if (!latestInputDef || latestInputDef->isBeforeInBlock(def))
                    {
                        latestInputDef = def;
                    }
                }
            }
        }

        // Set insertion point
        if (latestInputDef)
        {
            builder.setInsertionPointAfter(latestInputDef);
        }
        else
        {
            // If no inputs are defined in the block (all are block args or from outside),
            // we can insert at the start, OR (safer) at the position of the first compute op.
            builder.setInsertionPoint(ops.front());
        }

        SmallVector<Value> callArgs;
        for (Value v : inputs)
            callArgs.push_back(v);

        func::CallOp callOp = builder.create<func::CallOp>(loop.getLoc(), kernelFunc, callArgs);

        // Replace usages of the original results with the call results
        for (auto [resIdx, originalVal] : llvm::enumerate(outputs))
        {
            Value v = originalVal;
            v.replaceAllUsesWith(callOp.getResult(resIdx));
        }

        // 5. Cleanup moved ops
        // We iterate backwards to safely erase
        for (Operation *op : llvm::reverse(ops))
        {
            op->erase();
        }
    }

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        SymbolTable symbolTable(module);

        // We iterate over scf.forall loops
        module.walk([&](scf::ForallOp forallOp) { extractKernelsFromLoop(forallOp, module, symbolTable); });
    }
};
} // anonymous namespace

namespace mlir
{
namespace multivic
{

std::unique_ptr<Pass> createOutlineWorkerCoreComputationsPass()
{
    return std::make_unique<OutlineWorkerCoreComputationsPass>();
}

} // namespace multivic
} // namespace mlir
