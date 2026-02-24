#include "multivic/Analysis/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/IRMapping.h"

#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_EXPORTSCHEDULEPASS
#include "multivic/Analysis/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
// Simple struct to represent a node in the DAG, before JSON serialization
struct DagNode
{
    std::string id;
    std::string core;
    std::string type;
    std::vector<std::string> dependsOn; // List of node IDs this node depends on
    std::string snippetFile = "";

    // Optional DMA fields
    std::string shape = "";
    std::string dataType = "";
};

struct ExportSchedulePass : public multivic::impl::ExportSchedulePassBase<ExportSchedulePass>
{
    using Base = multivic::impl::ExportSchedulePassBase<ExportSchedulePass>;
    using Base::Base;

    void exportToJson(const std::vector<DagNode> &dag, const std::string &filename)
    {
        llvm::json::Array jsonDag;
        for (const auto &node : dag)
        {
            llvm::json::Array deps;
            for (const auto &dep : node.dependsOn)
            {
                deps.push_back(dep);
            }

            llvm::json::Object jsonNode{
                {"id", node.id}, {"core", node.core}, {"type", node.type}, {"depends_on", std::move(deps)}};

            if (!node.snippetFile.empty())
            {
                jsonNode["snippet_file"] = node.snippetFile;
            }

            if (node.type == "dma")
            {
                jsonNode["shape"] = node.shape;
                jsonNode["data_type"] = node.dataType;
            }

            jsonDag.push_back(std::move(jsonNode));
        }

        llvm::json::Object root{{"schedule_dag", std::move(jsonDag)}};

        std::error_code EC;
        llvm::raw_fd_ostream os(filename, EC, llvm::sys::fs::OF_Text);
        if (!EC)
        {
            // The "{0:2}" tells formatv to take the 0th argument and format it
            // with an indentation level of 2 spaces.
            os << llvm::formatv("{0:2}\n", llvm::json::Value(std::move(root)));
        }
        else
        {
            llvm::errs() << "Error opening file for schedule export: " << EC.message() << "\n";
        }
    }

    void outlineToFunction(OpBuilder &builder, ModuleOp module, const std::string &funcName,
                           const std::vector<Operation *> &ops)
    {
        llvm::SetVector<Value> inputs;
        llvm::SetVector<Value> outputs;
        llvm::SmallPtrSet<Operation *, 16> opSet(ops.begin(), ops.end());

        // HELPER: Checks if an operation is inside our outlined set (including nested ops)
        auto isInsideOutlinedSet = [&](Operation *op) {
            while (op)
            {
                if (opSet.count(op))
                    return true;
                op = op->getParentOp();
            }
            return false;
        };

        // 1. Identify Cross-Boundary Values (Region-Aware)
        for (Operation *topOp : ops)
        {
            topOp->walk([&](Operation *op) {
                // Check Operands (Inputs)
                for (Value operand : op->getOperands())
                {
                    bool isExternal = false;
                    if (Operation *defOp = operand.getDefiningOp())
                    {
                        // It's defined by an operation. Is that operation outside?
                        isExternal = !isInsideOutlinedSet(defOp);
                    }
                    else
                    {
                        // It's a block argument.
                        auto blockArg = cast<BlockArgument>(operand);
                        Operation *parentOp = blockArg.getOwner()->getParentOp();
                        // If its parent operation isn't in our set, it's an external input.
                        isExternal = !parentOp || !isInsideOutlinedSet(parentOp);
                    }

                    if (isExternal)
                    {
                        inputs.insert(operand);
                    }
                }

                // Check Results (Outputs)
                for (Value result : op->getResults())
                {
                    for (Operation *user : result.getUsers())
                    {
                        if (!isInsideOutlinedSet(user))
                        {
                            outputs.insert(result);
                            break; // Only need to insert the output once
                        }
                    }
                }
            });
        }

        // 2. Build the new Function Signature
        SmallVector<Type> argTypes;
        for (Value v : inputs)
            argTypes.push_back(v.getType());
        SmallVector<Type> resTypes;
        for (Value v : outputs)
            resTypes.push_back(v.getType());

        auto funcType = builder.getFunctionType(argTypes, resTypes);

        // 3. Create the Function at the Module level
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToEnd(module.getBody());
        auto outlinedFunc = builder.create<func::FuncOp>(ops.front()->getLoc(), funcName, funcType);
        outlinedFunc.setPrivate();

        // 4. Create CallOp in the ORIGINAL block
        OpBuilder callBuilder(ops.front());
        SmallVector<Value> callOperands(inputs.begin(), inputs.end());
        auto callOp = callBuilder.create<func::CallOp>(ops.front()->getLoc(), outlinedFunc, callOperands);

        // 5. Replace external uses of the outputs
        for (auto [i, v] : llvm::enumerate(outputs))
        {
            Value useV = v;
            useV.replaceUsesWithIf(callOp.getResult(i),
                                   [&](OpOperand &use) { return !isInsideOutlinedSet(use.getOwner()); });
        }

        // 6. Set up the new function's entry block
        Block *entryBlock = outlinedFunc.addEntryBlock();
        IRMapping mapping;
        for (auto [i, val] : llvm::enumerate(inputs))
        {
            mapping.map(val, entryBlock->getArgument(i));
        }

        // 7. Move operations to the new function
        for (Operation *op : ops)
        {
            op->moveBefore(entryBlock, entryBlock->end());
        }

        // 8. Map the operands inside all moved operations (including nested ones)
        for (Operation *topOp : ops)
        {
            topOp->walk([&](Operation *op) {
                for (OpOperand &operand : op->getOpOperands())
                {
                    if (inputs.count(operand.get()))
                    {
                        operand.set(mapping.lookup(operand.get()));
                    }
                }
            });
        }

        // 9. Create Return statement for the outlined function
        OpBuilder retBuilder(entryBlock, entryBlock->end());
        SmallVector<Value> retVals;
        for (Value v : outputs)
        {
            retVals.push_back(v);
        }
        retBuilder.create<func::ReturnOp>(ops.back()->getLoc(), retVals);
    }

    void runOnOperation() override
    {
        ModuleOp module = getOperation();

        // Only run this pass on the management module, which contains the model function
        auto moduleName = module.getName();
        if (!moduleName || moduleName.value() != "management_domain")
            return;

        auto modelFunc = module.lookupSymbol<func::FuncOp>("model");
        if (!modelFunc)
            return;

        OpBuilder builder(module.getContext());
        std::vector<DagNode> scheduleDag;

        int computeCounter = 0;
        int dmaCounter = 0;
        int wcKernelCounter = 0;

        // Tracks the ID of the last kernel launched on each worker core
        std::map<int64_t, std::string> latestWorkerBlock;
        std::vector<std::string> currentDeps;

        // Accumulator for operations belonging to the current compute block
        std::vector<Operation *> currentComputeOps;

        // Helper lambda to commit the current MC block to the DAG (Only if the current block contains operations)
        auto commitComputeBlock = [&]() {
            if (!currentComputeOps.empty())
            {
                std::string computeId = "mc_compute_" + std::to_string(computeCounter++);

                // 1. Add to DAG
                scheduleDag.push_back({computeId, "MC", "compute", currentDeps, computeId + ".ll", "", ""});

                // 2. Outline the operations into a new function
                outlineToFunction(builder, module, computeId, currentComputeOps);

                currentDeps = {computeId};
                currentComputeOps.clear();
            }
        };

        // Walk the operations sequentially
        Block &mainBlock = modelFunc.front();

        for (Operation &op : llvm::make_early_inc_range(mainBlock.getOperations()))
        {
            // Never outline the terminator
            if (op.hasTrait<OpTrait::IsTerminator>())
            {
                commitComputeBlock();
                continue;
            }

            // Detect DMA
            if (auto copyOp = dyn_cast<memref::CopyOp>(&op))
            {
                auto srcType = cast<MemRefType>(copyOp.getSource().getType());
                auto dstType = cast<MemRefType>(copyOp.getTarget().getType());

                auto isSpm = [](MemRefType type) {
                    if (auto intAttr = dyn_cast_or_null<IntegerAttr>(type.getMemorySpace()))
                        return intAttr.getInt() == 1;
                    return false;
                };

                if (isSpm(srcType) || isSpm(dstType))
                {
                    commitComputeBlock();

                    // Extract shape into a string "[1, 1, 18, 34]"
                    std::string shapeStr = "[";
                    auto shape = srcType.getShape();
                    for (size_t i = 0; i < shape.size(); ++i)
                    {
                        shapeStr += std::to_string(shape[i]);
                        if (i < shape.size() - 1)
                            shapeStr += ", ";
                    }
                    shapeStr += "]";

                    // Extract data type
                    std::string typeStr;
                    llvm::raw_string_ostream(typeStr) << srcType.getElementType();

                    std::string dmaId = "mc_dma_" + std::to_string(dmaCounter++);
                    scheduleDag.push_back({dmaId, "MC", "dma", currentDeps, "", shapeStr, typeStr});
                    currentDeps = {dmaId};
                    continue;
                }
            }

            // Detect Kernel Launch
            if (auto callOp = dyn_cast<func::CallOp>(&op))
            {
                if (callOp->hasAttr("multivic.kernel_id"))
                {
                    commitComputeBlock();

                    auto coreIdAttr = callOp->getAttrOfType<IntegerAttr>("multivic.worker_core_id");
                    auto kernelIdAttr = callOp->getAttrOfType<IntegerAttr>("multivic.kernel_id");

                    int64_t coreId = coreIdAttr.getInt();
                    std::string wcBlockId = "wc_launch_" + std::to_string(wcKernelCounter++);
                    std::string snippetName = "worker_kernel_" + std::to_string(kernelIdAttr.getInt()) + ".ll";

                    scheduleDag.push_back(
                        {wcBlockId, "WC_" + std::to_string(coreId), "worker_kernel", currentDeps, snippetName, "", ""});

                    latestWorkerBlock[coreId] = wcBlockId;
                    continue;
                }
            }

            // Detect waits (synchronization)
            if (op.getName().getStringRef() == "multivic.wait_worker")
            {
                commitComputeBlock();

                auto coreIdAttr = op.getAttrOfType<IntegerAttr>("worker_core_id");
                currentDeps.push_back(latestWorkerBlock[coreIdAttr.getInt()]);
                continue;
            }
            // Fallback: Add to current Compute block
            currentComputeOps.push_back(&op);
        }

        exportToJson(scheduleDag, this->outputFile);
    }
};
} // anonymous namespace

namespace mlir::multivic
{
std::unique_ptr<Pass> createExportSchedulePass()
{
    return std::make_unique<ExportSchedulePass>();
}
} // namespace mlir::multivic
