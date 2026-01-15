#include "multivic/Dialect/MultiVicDialect.h"
#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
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

    // Cache of generated kernels to allow reuse
    SmallVector<func::FuncOp> generatedKernels;

    // Ops that can be skipped over while grouping (constants, empty, etc)
    // but might be cloned later if they are dependencies.
    // This function recursively checks if an op and its dependencies are all "glue" ops.
    bool isGlueOp(Operation *op)
    {
        if (!op)
            return false;

        // Direct glue ops
        if (isa<arith::ConstantOp>(op) || isa<tensor::SplatOp>(op))
            return true;

        // Extract slice from a glue op is also a glue op
        if (auto extractSlice = dyn_cast<tensor::ExtractSliceOp>(op))
        {
            return isGlueOp(extractSlice.getSource().getDefiningOp());
        }

        return false;
    }

    // Collects all glue ops in a dependency chain (e.g., extract_slice + its source constant)
    void collectGlueOps(Operation *op, llvm::SetVector<Operation *> &glueOps)
    {
        if (!op || glueOps.count(op))
            return;

        if (isa<arith::ConstantOp>(op) || isa<tensor::SplatOp>(op))
        {
            glueOps.insert(op);
            return;
        }

        if (auto extractSlice = dyn_cast<tensor::ExtractSliceOp>(op))
        {
            // First collect dependencies, then add this op (to ensure correct clone order)
            collectGlueOps(extractSlice.getSource().getDefiningOp(), glueOps);
            glueOps.insert(op);
        }
    }

    // Helper: converts static types to dynamic types (e.g., tensor<32xf32> -> tensor<?xf32>)
    // Only applies the conversion if useDynamicKernelParams is enabled
    Type makeDynamic(Type type)
    {
        if (!useDynamicKernelParams)
            return type;

        if (auto tensorTy = dyn_cast<RankedTensorType>(type))
        {
            return RankedTensorType::get(SmallVector<int64_t>(tensorTy.getRank(), ShapedType::kDynamic),
                                         tensorTy.getElementType(), tensorTy.getEncoding());
        }
        return type;
    }

    // --- Deduplication helpers ---
    bool areAttributesEquivalent(DictionaryAttr a, DictionaryAttr b)
    {
        // Ignore attriburtes that dont affect logic, like multivic.worker_core_id
        auto shouldIgnore = [](StringRef name) {
            return name == "multivic.worker_core_id" || name == "multivic.target";
        };

        for (auto namedAttr : a)
        {
            if (shouldIgnore(namedAttr.getName()))
                continue;
            if (!b.contains(namedAttr.getName()))
                return false;
        }

        for (auto namedAttr : b)
        {
            if (shouldIgnore(namedAttr.getName()))
                continue;
            if (!a.contains(namedAttr.getName()))
                return false;
        }
        return true;
    }

    // Checks if a set of ops is equivalent to an existing function
    bool isStructurallyEquivalent(func::FuncOp existingFunc, const llvm::SetVector<Operation *> &candidateOps,
                                  TypeRange inputTypes, TypeRange outputTypes)
    {
        // Check the signature
        FunctionType fnType = existingFunc.getFunctionType();
        if (TypeRange(fnType.getInputs()) != inputTypes)
            return false;
        if (TypeRange(fnType.getResults()) != outputTypes)
            return false;

        // Check the body
        Block &existingBlock = existingFunc.front();
        auto &existingOps = existingBlock.getOperations();

        auto itExisting = existingOps.begin();
        auto itCandidate = candidateOps.begin();

        while (itCandidate != candidateOps.end())
        {
            Operation *candOp = *itCandidate;

            while (itExisting != existingOps.end() && itExisting->getName() != candOp->getName())
            {
                ++itExisting;
            }

            if (itExisting == existingOps.end())
                return false; // Op not found

            Operation *existOp = &*itExisting;

            // Attribute check
            if (!areAttributesEquivalent(candOp->getAttrDictionary(), existOp->getAttrDictionary()))
                return false;

            // Note: Candidate has static types, Existing has dynamic types (already converted)
            if (candOp->getNumResults() != existOp->getNumResults())
                return false;
            for (auto [resCand, resExist] : llvm::zip(candOp->getResults(), existOp->getResults()))
            {
                if (makeDynamic(resCand.getType()) != resExist.getType())
                    return false;
            }

            ++itExisting;
            ++itCandidate;
        }

        return true;
    }

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        MLIRContext *context = &getContext();
        SymbolTable symbolTable(module);
        generatedKernels.clear();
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
                    // Check if operation has an assigned worker_core_id
                    IntegerAttr startCoreId;
                    if (op.hasAttr("multivic.worker_core_id"))
                    {
                        startCoreId = op.getAttrOfType<IntegerAttr>("multivic.worker_core_id");
                    }
                    else
                    {
                        ++it;
                        continue;
                    }

                    // Found the start of a cluster, now gather all ops in this cluster
                    llvm::SetVector<Operation *> kernelOps;

                    while (it != block.end())
                    {
                        // Skip glue ops in terms of adding to kernelOps immediately
                        // Usually glue ops don't have worker_core_id, but are captured as dependencies later.
                        if (isGlueOp(&(*it)))
                        {
                            ++it;
                            continue;
                        }

                        // Check Core ID match
                        if (auto attr = it->getAttrOfType<IntegerAttr>("multivic.worker_core_id"))
                        {
                            if (attr == startCoreId)
                            {
                                kernelOps.insert(&(*it));
                                ++it;
                                continue;
                            }
                        }

                        break;
                    }

                    // it points to the first op after the cluster
                    // Outline the kernelOps into a new function and then continue the loop

                    outlineOps(kernelOps, hostFunc, symbolTable, kernelCounter++);
                }
            }
        });
    }

    void outlineOps(const llvm::SetVector<Operation *> &ops, func::FuncOp hostFunc, SymbolTable &symbolTable,
                    int kernelId)
    {
        if (ops.empty())
            return;

        Operation *firstOp = ops.front();
        Location loc = firstOp->getLoc();
        OpBuilder hostBuilder(firstOp);

        IntegerAttr coreIdAttr = firstOp->getAttrOfType<IntegerAttr>("multivic.worker_core_id");

        // --- Analysis Phase ---
        llvm::SetVector<Value> inputs;
        llvm::SetVector<Value> outputs;
        llvm::SetVector<Operation *> constantsToClone;

        for (Operation *op : ops)
        {
            // Identify inputs
            op->walk([&](Operation *nestedOp) {
                for (Value v : nestedOp->getOperands())
                {
                    Operation *defOp = v.getDefiningOp();

                    if (defOp)
                    {
                        if (ops.count(defOp))
                            continue; // Defined inside cluster

                        // Is defined inside the region of the current op
                        // (e.g. result of an op inside a linalg.generic block)
                        // Note: 'op' is the top-level root of this walk.
                        if (op->isAncestor(defOp))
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
                    if (isGlueOp(defOp))
                    {
                        collectGlueOps(defOp, constantsToClone);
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
                    if (!ops.count(user))
                    {
                        outputs.insert(result);
                        break; // One external user is enough
                    }
                }
            }
        }

        // --- Creation Phase ---

        // Prepare Dynamic Signatures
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

        // Check for existing equivalent kernel
        func::FuncOp kernelFunc = nullptr;
        for (auto existing : generatedKernels)
        {
            if (isStructurallyEquivalent(existing, ops, inputTypes, outputTypes))
            {
                kernelFunc = existing;
                break;
            }
        }

        // Create function (if not reused)
        if (!kernelFunc)
        {
            std::string name = (hostFunc.getName() + "_worker_kernel_" + std::to_string(kernelId)).str();
            auto funcType = hostBuilder.getFunctionType(inputTypes, outputTypes);

            OpBuilder moduleBuilder(hostFunc);
            kernelFunc = moduleBuilder.create<func::FuncOp>(loc, name, funcType);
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
                Operation *cloned = kernelBuilder.clone(*cOp, mapper);
                mapper.map(cOp->getResult(0), cloned->getResult(0));
            }

            // Clone operations
            for (Operation *op : ops)
            {
                Operation *cloned = kernelBuilder.clone(*op, mapper);

                // Remove Core ID from generic kernel body
                cloned->removeAttr("multivic.worker_core_id");

                // Dynamic Results (only if using dynamic params)
                if (useDynamicKernelParams)
                {
                    for (Value result : cloned->getResults())
                    {
                        if (auto tensorType = dyn_cast<RankedTensorType>(result.getType()))
                        {
                            result.setType(makeDynamic(tensorType));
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

            generatedKernels.push_back(kernelFunc);
        }

        // --- Call generation phase ---
        // Cast static host inputs to dynamic kernel inputs (only if using dynamic params)
        SmallVector<Value> castedInputs;
        for (auto [input, targetType] : llvm::zip(inputs, inputTypes))
        {
            if (useDynamicKernelParams && input.getType() != targetType)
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

        // Attach worker_core_id to call
        if (coreIdAttr)
        {
            callOp->setAttr("multivic.worker_core_id", coreIdAttr);
        }

        // Cast dynamic outputs to static shapes (only if using dynamic params)
        auto outputIt = outputs.begin();
        for (Value dynResult : callOp.getResults())
        {
            Value originalResults = *outputIt++;

            if (useDynamicKernelParams && dynResult.getType() != originalResults.getType())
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
        auto reversedOps = llvm::reverse(ops);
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
