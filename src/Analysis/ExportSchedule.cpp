#include "multivic/Analysis/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"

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

            llvm::json::Object jsonNode{{"id", node.id},
                                        {"core", node.core},
                                        {"type", node.type},
                                        {"snippet_file", node.id + ".ll"}, // Expected snippet filename
                                        {"depends_on", std::move(deps)}};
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

        int mcBlockCounter = 0;
        int wcKernelCounter = 0;

        // Tracks the ID of the last kernel launched on each worker core
        std::map<int64_t, std::string> latestWorkerBlock;

        std::string currentMcBlockId = "mc_block_0";
        std::vector<std::string> currentMcDeps;

        // Helper lambda to commit the current MC block to the DAG
        auto commitMcBlock = [&]() {
            scheduleDAG.push_back({currentMcBlockId, "MC", "compute_and_dma", currentMcDeps});
        };

        // Walk the operations sequentially
        for (Block &block : modelFunc.getBlocks())
        {
            for (Operation &op : block.getOperations())
            {
                // Tag the operation with the current MC block ID
                op.setAttr("multivic.wcet_block_id", builder.getStringAttr(currentMcBlockId));

                // Check for split point: asynchronous kernel launch
                if (auto callOp = dyn_cast<func::CallOp>(&op))
                {
                    if (callOp->hasAttr("multivic.kernel_id"))
                    {
                        auto coreIdAttr = callOp->getAttrOfType<IntegerAttr>("multivic.worker_core_id");
                        int64_t coreId = coreIdAttr.getInt();

                        // Commit the setup phase of the Management Core
                        commitMcBlock();

                        // Create the worker core node
                        std::string wcBlockId =
                            "wc_" + std::to_string(coreId) + "_kernel_" + std::to_string(wcKernelCounter++);
                        scheduleDAG.push_back(
                            {wcBlockId, "WC_" + std::to_string(coreId), "kernel", {currentMcBlockId}});
                        latestWorkerBlock[coreId] = wcBlockId;

                        // Start a new MC block after the kernel launch
                        currentMcDeps = {currentMcBlockId};
                        currentMcBlockId = "mc_block_" + std::to_string(++mcBlockCounter);
                    }
                }

                // Check for split point B: Synchronization/Wait
                else if (op.getName().getStringRef() == "multivic.wait_worker")
                {
                    auto coreIdAttr = op.getAttrOfType<IntegerAttr>("worker_core_id");
                    int64_t coreId = coreIdAttr.getInt();

                    // Commit the MC work that happened *before* the wait
                    commitMcBlock();

                    // The new MC block depends on the worker block that just finished and the previous MC block
                    currentMcDeps = {currentMcBlockId, latestWorkerBlock[coreId]};
                    currentMcBlockId = "mc_block_" + std::to_string(++mcBlockCounter);

                    // Overwrite the attribute on the wait operation, it acts as a barrier and belongs to the new block
                    op.setAttr("multivic.wcet_block_id", builder.getStringAttr(currentMcBlockId));
                }
            }
        }

        // Commit the final MC block
        commitMcBlock();

        exportToJson(scheduleDAG, "schedule.json");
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
