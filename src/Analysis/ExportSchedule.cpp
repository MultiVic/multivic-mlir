#include "multivic/Analysis/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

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

        Builder builder(module.getContext());
        std::vector<DagNode> scheduleDAG;

        int mcComputeCounter = 0;
        int mcDMACounter = 0;
        int wcKernelCounter = 0;

        // Tracks the ID of the last kernel launched on each worker core
        std::map<int64_t, std::string> latestWorkerBlock;
        std::vector<std::string> currentDeps;

        bool currentComputeHasOps = false;
        std::string currentComputeId = "mc_compute_0";

        // Helper lambda to commit the current MC block to the DAG (Only if the current block contains operations)
        auto commitComputeBlock = [&]() {
            if (currentComputeHasOps)
            {
                scheduleDAG.push_back({currentComputeId, "MC", "compute", currentDeps, currentComputeId + ".ll"});
                currentDeps = {currentComputeId}; // The next node depends on this compute
                currentComputeId = "mc_compute_" + std::to_string(++mcComputeCounter);
                currentComputeHasOps = false;
            }
        };

        // Walk the operations sequentially
        for (Block &block : modelFunc.getBlocks())
        {
            for (Operation &op : block.getOperations())
            {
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
                        commitComputeBlock(); // Close out any preceding compute ops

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

                        std::string dmaId = "mc_dma_" + std::to_string(mcDMACounter++);
                        op.setAttr("multivic.wcet_block_id", builder.getStringAttr(dmaId));

                        scheduleDAG.push_back({dmaId, "MC", "dma", currentDeps, "", shapeStr, typeStr});

                        currentDeps = {dmaId}; // Next block depends on this DMA
                        continue;              // Move to next op
                    }
                }

                // Check for split point: asynchronous kernel launch
                if (auto callOp = dyn_cast<func::CallOp>(&op))
                {
                    if (callOp->hasAttr("multivic.kernel_id"))
                    {
                        commitComputeBlock();

                        auto coreIdAttr = callOp->getAttrOfType<IntegerAttr>("multivic.worker_core_id");
                        auto kernelIdAttr = callOp->getAttrOfType<IntegerAttr>("multivic.kernel_id");
                        int64_t coreId = coreIdAttr.getInt();
                        int64_t kernelId = kernelIdAttr.getInt();

                        std::string wcBlockId =
                            "wc_" + std::to_string(coreId) + "_kernel_" + std::to_string(wcKernelCounter++);

                        std::string snippetName = "worker_kernel_" + std::to_string(kernelId) + ".ll";

                        op.setAttr("multivic.wcet_block_id", builder.getStringAttr(wcBlockId));

                        scheduleDAG.push_back(
                            {wcBlockId, "WC_" + std::to_string(coreId), "worker_kernel", currentDeps, snippetName});
                        latestWorkerBlock[coreId] = wcBlockId;

                        continue;
                    }
                }

                // Tag the operation with the current MC block ID
                // If it's not a DMA, it belongs to the current compute block (for now)
                op.setAttr("multivic.wcet_block_id", builder.getStringAttr(currentComputeId));
                currentComputeHasOps = true;

                // Check for split point B: Synchronization/Wait
                if (op.getName().getStringRef() == "multivic.wait_worker")
                {
                    commitComputeBlock();

                    auto coreIdAttr = op.getAttrOfType<IntegerAttr>("worker_core_id");
                    int64_t coreId = coreIdAttr.getInt();

                    // Next node requires the MC's previous step AND the worker kernel to finish
                    currentDeps.push_back(latestWorkerBlock[coreId]);
                }
            }
        }

        // Commit the final MC block
        commitComputeBlock();

        exportToJson(scheduleDAG, this->outputFile);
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
