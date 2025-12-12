#include "multivic/Analysis/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "multivic/Dialect/MultiVicDialect.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_CLUSTERWORKEROPSPASS
#include "multivic/Analysis/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
struct ClusterWorkerOpsPass : public multivic::impl::ClusterWorkerOpsPassBase<ClusterWorkerOpsPass>
{
    using Base = multivic::impl::ClusterWorkerOpsPassBase<ClusterWorkerOpsPass>;
    using Base::Base;

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        int globalClusterId = 0;

        module.walk([&](func::FuncOp funcOp) {
            for (Block &block : funcOp.getBody())
            {
                int currentClusterId = -1;
                bool insideCluster = false;

                for (Operation &op : block)
                {
                    // Check if marked for worker core
                    if (op.hasAttr("multivic.target") &&
                        op.getAttrOfType<multivic::TargetAttr>("multivic.target").getValue() ==
                            multivic::Target::WorkerCore)
                    {
                        if (!insideCluster)
                        {
                            // Start of a new cluster
                            insideCluster = true;
                            currentClusterId = globalClusterId++;
                        }
                        // Mark operation with current cluster ID
                        op.setAttr("multivic.cluster_id",
                                   IntegerAttr::get(IntegerType::get(op.getContext(), 32), currentClusterId));
                    }
                    else
                    {
                        // Break cluster if we were inside one
                        insideCluster = false;
                    }
                }
            }
        });
    }
};
} // anonymous namespace

namespace mlir::multivic
{
std::unique_ptr<Pass> createClusterWorkerOpsPass()
{
    return std::make_unique<ClusterWorkerOpsPass>();
}
} // namespace mlir::multivic
