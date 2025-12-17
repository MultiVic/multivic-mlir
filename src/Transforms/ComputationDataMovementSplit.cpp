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

    // Helper to check if an op should be cloned (constant) or passed as arg
    bool isCloneable(Operation *op)
    {
        return op && (isa<arith::ConstantOp>(op) || isa<tensor::SplatOp>(op));
    }

    // Helper: converts static types to dynamic types (e.g., tensor<32xf32> -> tensor<?xf32>)
    Type makeDynamic(Type type)
    {
        if (auto tensorTy = dyn_cast<RankedTensorType>(type))
        {
            return RankedTensorType::get(SmallVector<int64_t>(tensorTy.getRank(), ShapedType::kDynamic),
                                         tensorTy.getElementType(), tensorTy.getEncoding());
        }
        return type;
    }

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        MLIRContext *context = &getContext();
        SymbolTable symbolTable(module);
        int kernelCounter = 0;

        module.walk([&](func::FuncOp hostFunc) {
            // Skip already outlined kernels
            if (hostFunc->hasAttr("multivic.worker_kernel"))
                return;

            for (Block &block : hostFunc.getBody())
            {
                auto it = block.begin();
                while (it != block.end())
                {
                    auto &op = *it;

                    // Check if this op is the start of a cluster
                    // Check if operation has an assigned cluster_id
                    if (!op.hasAttr("multivic.cluster_id"))
                    {
                        ++it;
                        continue;
                    }

                    int currentClusterId = op.getAttrOfType<IntegerAttr>("multivic.cluster_id").getInt();

                    // Found the start of a cluster, now gather all ops in this cluster
                    llvm::SetVector<Operation *> clusterOps;

                    while (it != block.end())
                    {
                        if (auto attr = it->getAttrOfType<IntegerAttr>("multivic.cluster_id"))
                        {
                            if (attr.getInt() == currentClusterId)
                            {
                                clusterOps.insert(&(*it));
                                ++it;
                                continue;
                            }
                        }

                        // Check if it is a "Glue" op that we should skip over.
                        if (isCloneable(&(*it)))
                        {
                            // It's a constant/empty op sitting between kernel ops.
                            // We leave it in the host block (don't add to clusterOps).
                            // But we continue the loop to find the rest of the cluster.
                            ++it;
                            continue;
                        }

                        break; // End of cluster (id changed or no id)
                    }

                    // it points to the first op after the cluster
                    // Outline the clusterOps into a new function and then continue the loop

                    outlineCluster(clusterOps, hostFunc, symbolTable, kernelCounter++);
                }
            }
        });
    }

    void outlineCluster(const llvm::SetVector<Operation *> &clusterOps, func::FuncOp hostFunc, SymbolTable &symbolTable,
                        int kernelId)
    {
        if (clusterOps.empty())
            return;

        Operation *firstOp = clusterOps.front();
        Location loc = firstOp->getLoc();
        OpBuilder hostBuilder(firstOp);

        // --- Analysis Phase ---
        llvm::SetVector<Value> inputs;
        llvm::SetVector<Value> outputs;
        llvm::SetVector<Operation *> constantsToClone;

        for (Operation *op : clusterOps)
        {
            // Identify inputs
            op->walk([&](Operation *nestedOp) {
                for (Value v : nestedOp->getOperands())
                {
                    Operation *defOp = v.getDefiningOp();

                    if (defOp)
                    {
                        if (clusterOps.count(defOp))
                            continue; // Defined inside cluster

                        // Is defined inside the region of the current op
                        // (e.g. result of an op inside a linalg.generic block)
                        // Note: 'op' is the top-level root of this walk.
                        else if (op->isAncestor(defOp))
                            continue; // Defined inside cluster region
                    }
                    else
                    {
                        // Check if the block belongs to a region rooted inside 'clusterOp'
                        Operation *parentOp = v.getParentRegion()->getParentOp();
                        if (op == parentOp || op->isAncestor(parentOp))
                        {
                            continue; // Defined inside cluster region
                        }
                    }

                    // If not internal, it is a dependency we must capture
                    if (isCloneable(defOp))
                    {
                        constantsToClone.insert(defOp);
                    }
                    else
                    {
                        inputs.insert(v);
                    }
                }
            });

            // Identify Outputs
            for (Value result : op->getResults())
            {
                for (Operation *user : result.getUsers())
                {
                    // If a user is NOT in the cluster, this result is a Live-Out
                    if (!clusterOps.count(user))
                    {
                        outputs.insert(result);
                        break; // One external user is enough
                    }
                }
            }
        }

        // --- Creation Phase ---

        // Prepare Types
        SmallVector<Type> inputTypes;
        for (Value v : inputs)
        {
            inputTypes.push_back(makeDynamic(v.getType()));
        }

        SmallVector<Type> outputTypes;
        for (Value v : outputs)
        {
            outputTypes.push_back(makeDynamic(v.getType()));
        }

        // Create function
        std::string name = (hostFunc.getName() + "_worker_kernel_" + std::to_string(kernelId)).str();
        auto funcType = hostBuilder.getFunctionType(inputTypes, outputTypes);

        OpBuilder moduleBuilder(hostFunc);
        auto kernelFunc = moduleBuilder.create<func::FuncOp>(loc, name, funcType);
        kernelFunc->setAttr("multivic.worker_kernel", hostBuilder.getUnitAttr());
        // kernelFunc->setAttr("llvm.bareptr", hostBuilder.getUnitAttr());
        kernelFunc.setPrivate();
        symbolTable.insert(kernelFunc);

        // Implementation phase
        Block *entryBlock = kernelFunc.addEntryBlock();
        OpBuilder kernelBuilder = OpBuilder::atBlockEnd(entryBlock);
        IRMapping mapper;

        // Map inputs to block args
        int argIdx = 0;
        for (Value v : inputs)
        {
            mapper.map(v, entryBlock->getArgument(argIdx++));
        }

        // Clone constants
        for (Operation *cOp : constantsToClone)
        {
            Operation *cloned = kernelBuilder.clone(*cOp);
            mapper.map(cOp->getResult(0), cloned->getResult(0));
        }

        // Clone cluster operations
        for (Operation *op : clusterOps)
        {
            Operation *cloned = kernelBuilder.clone(*op, mapper);

            // Produce dynamic results
            for (Value result : cloned->getResults())
            {
                if (auto tensorType = dyn_cast<RankedTensorType>(result.getType()))
                {
                    Type dynamicType = makeDynamic(tensorType);
                    if (tensorType != dynamicType)
                    {
                        // Modify the type of the Value in-place.
                        // This is valid for Linalg ops as they support dynamic shapes.
                        result.setType(dynamicType);
                    }
                }
            }
        }

        // Create return
        SmallVector<Value> returns;
        for (Value out : outputs)
        {
            returns.push_back(mapper.lookup(out));
        }
        kernelBuilder.create<func::ReturnOp>(loc, returns);

        // --- Call generation phase ---
        // Cast static host inputs to dynamic kernel inputs
        SmallVector<Value> castedInputs;
        for (auto [input, targetType] : llvm::zip(inputs, inputTypes))
        {
            if (input.getType() != targetType)
            {
                Value cast = hostBuilder.create<tensor::CastOp>(loc, targetType, input);
                castedInputs.push_back(cast);
            }
            else
            {
                castedInputs.push_back(input);
            }
        }

        auto callOp = hostBuilder.create<func::CallOp>(loc, kernelFunc, castedInputs);

        // Cast dynamic outputs to static shapes
        auto outputIt = outputs.begin();
        for (Value dynResult : callOp.getResults())
        {
            Value originalResults = *outputIt++;

            if (dynResult.getType() != originalResults.getType())
            {
                Value castBack = hostBuilder.create<tensor::CastOp>(loc, originalResults.getType(), dynResult);
                // Replace all uses of the original result with the casted value
                originalResults.replaceAllUsesWith(castBack);
            }
            else
            {
                // Types match, just replace uses directly
                originalResults.replaceAllUsesWith(dynResult);
            }
        }

        // Erase original ops (in reverse order to avoid use-def issues)
        auto reversedOps = llvm::reverse(clusterOps);
        for (Operation *op : reversedOps)
        {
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
