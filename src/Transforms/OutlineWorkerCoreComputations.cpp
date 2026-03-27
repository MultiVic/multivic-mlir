#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/AffineExpr.h"

namespace mlir::multivic
{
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

    static bool areEquivalent(Value a, Value b)
    {
        if (a == b)
            return true;

        auto subA = a.getDefiningOp<memref::SubViewOp>();
        auto subB = b.getDefiningOp<memref::SubViewOp>();

        // We only merge SubViews. Other ops might have side effects or be complex.
        if (!subA || !subB)
            return false;

        // 1. Check Source (must come from same buffer)
        if (subA.getSource() != subB.getSource())
            return false;

        // 2. Check Static/Dynamic Offsets, Sizes, Strides
        // getMixedX returns a vector of OpFoldResult (either Attribute or Value)
        // This handles both static constants and dynamic SSA value equivalence.
        if (subA.getMixedOffsets() != subB.getMixedOffsets())
            return false;
        if (subA.getMixedSizes() != subB.getMixedSizes())
            return false;
        if (subA.getMixedStrides() != subB.getMixedStrides())
            return false;

        return true;
    }

    static Type refineToStaticType(Value val)
    {
        Type type = val.getType();
        auto memRefType = dyn_cast<MemRefType>(val.getType());
        if (!memRefType || memRefType.hasStaticShape())
            return type;

        // We only try to fix SubViews for now
        auto subView = val.getDefiningOp<memref::SubViewOp>();
        if (!subView)
            return type;

        // Try to infer constant sizes from the SubView
        SmallVector<int64_t> staticShape;
        for (OpFoldResult size : subView.getMixedSizes())
        {
            if (auto attr = dyn_cast<Attribute>(size))
            {
                // It is already a constant attribute
                staticShape.push_back(cast<IntegerAttr>(attr).getInt());
            }
            else if (auto value = dyn_cast<Value>(size))
            {
                // It is an SSA Value (likely affine.min). Try to crack it.
                // We specifically look for the pattern: affine.min(constant_map)
                IntegerAttr constVal;
                auto defOp = value.getDefiningOp();

                // Check if it's an affine.min with a constant upper bound
                // TODO Implement support for edgecases, where the output can not be evenly tiled and we have some
                // remainder. This is a heuristic: If the map is (d0) -> (d0, 18), the result max is 18. But since we
                // know we have padding, we assume the "Tile Size" is the intended static size.
                if (auto minOp = dyn_cast_or_null<affine::AffineMinOp>(defOp))
                {
                    // Heuristic: The Tiling pass usually puts the Tile Size as the last result of the map
                    // e.g. (d0) -> (-d0 + 34, 18). We want 18.
                    auto map = minOp.getAffineMap();
                    if (map.getNumResults() > 0)
                    {
                        auto lastExpr = map.getResult(map.getNumResults() - 1);
                        if (auto constExpr = dyn_cast<AffineConstantExpr>(lastExpr))
                        {
                            staticShape.push_back(constExpr.getValue());
                            continue;
                        }
                    }
                }

                // If we can't analyze it, keep it dynamic
                staticShape.push_back(ShapedType::kDynamic);
            }
        }

        // Return new type with inferred static shape
        return MemRefType::get(staticShape, memRefType.getElementType(), memRefType.getLayout(),
                               memRefType.getMemorySpace());
    }

    void identifyOpsToMove(Block *block, Operation *yieldOp, llvm::SetVector<Operation *> &opsToMove,
                           llvm::SetVector<Operation *> &opsToStay)
    {
        // A. Initial Split based on Op Type
        for (Operation &op : *block)
        {
            if (&op == yieldOp)
            {
                opsToStay.insert(&op);
                continue;
            }

            // Policy: Keep View/Shape logic on Management Core to produce "Tiles".
            // Also keep CopyOp outside to handle initialization before kernel calls.
            //
            if (isa<memref::SubViewOp, memref::CastOp, memref::AllocOp, memref::CopyOp>(op))
            {
                opsToStay.insert(&op);
            }
            else
            {
                opsToMove.insert(&op);
            }
        }

        // B. Dependency Fixup
        // If an op we planned to MOVE is used by an op that must STAY, force it to STAY.
        bool changed = true;
        while (changed)
        {
            changed = false;
            SmallVector<Operation *> toTransfer;

            for (Operation *movingOp : opsToMove)
            {
                for (Operation *user : movingOp->getUsers())
                {
                    // Check if the user is inside the block and marked to stay
                    bool userIsStaying = (user->getBlock() == block) && opsToStay.count(user);

                    if (userIsStaying)
                    {
                        toTransfer.push_back(movingOp);
                        changed = true;
                        break;
                    }
                }
            }

            for (Operation *op : toTransfer)
            {
                opsToMove.remove(op);
                opsToStay.insert(op);
            }
        }
    }

    llvm::SetVector<Value> identifyCaptures(const llvm::SetVector<Operation *> &opsToMove, Block *bodyBlock,
                                            DenseMap<Value, Value> &captureMap)
    {
        llvm::SetVector<Value> uniqueCaptures;

        // Helper: Returns true if value 'v' is produced by one of the ops we are moving.
        auto isDefinedInside = [&](Value v) -> bool {
            // 1. Block Argument? (e.g. linalg inner block args)
            if (auto blockArg = dyn_cast<BlockArgument>(v))
            {
                Operation *parentOp = blockArg.getOwner()->getParentOp();
                // Walk up until we hit the body block level
                while (parentOp && parentOp->getBlock() != bodyBlock)
                {
                    parentOp = parentOp->getParentOp();
                }
                return parentOp && opsToMove.count(parentOp);
            }
            // 2. Op Result?
            if (Operation *defOp = v.getDefiningOp())
            {
                Operation *parentOp = defOp;
                while (parentOp && parentOp->getBlock() != bodyBlock)
                {
                    if (opsToMove.count(parentOp))
                        return true;
                    parentOp = parentOp->getParentOp();
                }
                return parentOp && opsToMove.count(parentOp);
            }
            return false;
        };

        // Capture collection
        llvm::SetVector<Value> rawCaptures;
        for (Operation *op : opsToMove)
        {
            op->walk([&](Operation *nestedOp) {
                for (Value operand : nestedOp->getOperands())
                {
                    if (!isDefinedInside(operand))
                    {
                        rawCaptures.insert(operand);
                    }
                }
            });
        }

        // Collect all "Raw" Captures first
        for (Operation *op : opsToMove)
        {
            op->walk([&](Operation *nestedOp) {
                for (Value operand : nestedOp->getOperands())
                {
                    if (!isDefinedInside(operand))
                    {
                        // Deduplication Check
                        Value canonical = nullptr;

                        // Check against existing unique captures
                        for (Value existing : uniqueCaptures)
                        {
                            if (areEquivalent(operand, existing))
                            {
                                canonical = existing;
                                break;
                            }
                        }

                        // If no equivalent found, this is a new unique capture
                        if (!canonical)
                        {
                            canonical = operand;
                            uniqueCaptures.insert(canonical);
                        }

                        // Record the mapping: This operand -> Canonical Capture
                        captureMap[operand] = canonical;
                    }
                }
            });
        }

        return uniqueCaptures;
    }

    func::FuncOp createKernelFunction(ModuleOp module, StringRef funcName, const llvm::SetVector<Value> &uniqueCaptures,
                                      const DenseMap<Value, Value> &captureMap,
                                      const llvm::SetVector<Operation *> &opsToMove)
    {
        OpBuilder builder(module.getContext());

        // 1. Define Signature
        SmallVector<Type> argTypes;
        for (Value v : uniqueCaptures)
            argTypes.push_back(refineToStaticType(v));

        // 2. Insert Function
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(module.getBody());

        auto kernelFunc = builder.create<func::FuncOp>(module.getLoc(), funcName,
                                                       FunctionType::get(module.getContext(), argTypes, {}));
        kernelFunc.setPrivate();

        // 3. Clone Logic
        Block *entryBlock = kernelFunc.addEntryBlock();
        IRMapping mapping;

        // 4. Map Canonical Captures to Block Arguments
        // We map the *Unique Value* to the *Kernel Argument*
        int argIdx = 0;
        for (Value unique : uniqueCaptures)
        {
            mapping.map(unique, entryBlock->getArgument(argIdx++));
        }

        // 5. Map Redundant Captures
        // Now we check the captureMap. If 'Value B' maps to 'Value A',
        // we must ensure 'Value B' in the IRMapping points to the SAME argument as 'Value A'.
        for (auto const &[raw, canonical] : captureMap)
        {
            if (raw != canonical)
            {
                // "raw" should map to the same new value that "canonical" maps to
                mapping.map(raw, mapping.lookup(canonical));
            }
        }

        builder.setInsertionPointToEnd(entryBlock);
        for (Operation *op : opsToMove) // SetVector preserves insertion order!
        {
            builder.clone(*op, mapping);
        }

        // 6. Cleanup: Remove self-copies (Would also be removed by canonicalize pass)
        // Merging arguments often creates 'memref.copy %arg0, %arg0'. Remove them.
        entryBlock->walk([&](memref::CopyOp copy) {
            if (copy.getSource() == copy.getTarget())
            {
                copy.erase();
            }
        });

        // Kernels return void (side effects via memref)
        builder.create<func::ReturnOp>(module.getLoc());

        return kernelFunc;
    }

    void replaceBodyWithCall(OpBuilder &builder, Block *block, Operation *yieldOp, func::FuncOp kernelFunc,
                             const llvm::SetVector<Value> &captures, llvm::SetVector<Operation *> &opsToMove)
    {
        // 1. Find Safe Insertion Point (Dominance Check)
        // The call must happen AFTER the last local definition of any captured value.
        Operation *latestDependency = nullptr;

        for (Value capture : captures)
        {
            if (Operation *defOp = capture.getDefiningOp())
            {
                if (defOp->getBlock() == block)
                {
                    if (!latestDependency || latestDependency->isBeforeInBlock(defOp))
                    {
                        latestDependency = defOp;
                    }
                }
            }
        }

        if (latestDependency)
        {
            builder.setInsertionPointAfter(latestDependency);
        }
        else
        {
            // Fallback: Insert at the location of the first op we are moving
            Operation *firstMovedOp = nullptr;
            if (!opsToMove.empty())
                firstMovedOp = opsToMove.front();

            if (firstMovedOp)
                builder.setInsertionPoint(firstMovedOp);
            else
                builder.setInsertionPoint(yieldOp);
        }

        SmallVector<Value> callArgs;
        FunctionType kernelType = kernelFunc.getFunctionType();

        for (auto [i, capture] : llvm::enumerate(captures))
        {
            Type requiredType = kernelType.getInput(i);

            if (capture.getType() != requiredType)
            {
                // Cast dynamic subview -> static arg type
                Value cast = builder.create<memref::CastOp>(block->getParentOp()->getLoc(), requiredType, capture);
                callArgs.push_back(cast);
            }
            else
            {
                callArgs.push_back(capture);
            }
        }

        // 2. Create Call
        builder.create<func::CallOp>(block->getParentOp()->getLoc(), kernelFunc, callArgs);

        // 3. Erase Old Ops (Reverse Order)
        // We take the vector to iterate in reverse safely
        SmallVector<Operation *> toErase = opsToMove.takeVector();
        for (Operation *op : llvm::reverse(toErase))
        {
            op->erase();
        }
    }

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        OpBuilder builder(module.getContext());

        // 1. Collect Loops (avoid iterator invalidation)
        SmallVector<scf::ForOp> loopsToOutline;
        module.walk([&](scf::ForOp forOp) {
            bool hasNestedLoop = false;
            forOp.getBody()->walk([&](scf::ForOp nested) { hasNestedLoop = true; });
            if (!hasNestedLoop)
                loopsToOutline.push_back(forOp);
        });

        int kernelId = 0;

        // 2. Process Each Loop
        for (scf::ForOp forOp : loopsToOutline)
        {
            Block *bodyBlock = forOp.getBody();
            Operation *yieldOp = bodyBlock->getTerminator();

            // Phase 1: Identify
            llvm::SetVector<Operation *> opsToMove, opsToStay;
            identifyOpsToMove(bodyBlock, yieldOp, opsToMove, opsToStay);

            // Phase 2: Capture
            DenseMap<Value, Value> captureMap;
            llvm::SetVector<Value> captures = identifyCaptures(opsToMove, bodyBlock, captureMap);

            // Phase 3: Create Kernel
            std::string funcName = "worker_kernel_" + std::to_string(kernelId++);
            func::FuncOp kernelFunc = createKernelFunction(module, funcName, captures, captureMap, opsToMove);
            kernelFunc->setAttr("multivic.worker_kernel", builder.getUnitAttr());

            // Phase 4: Replace
            replaceBodyWithCall(builder, bodyBlock, yieldOp, kernelFunc, captures, opsToMove);
        }
    }
};

} // namespace

std::unique_ptr<Pass> mlir::multivic::createOutlineWorkerCoreComputationsPass()
{
    return std::make_unique<OutlineWorkerCoreComputationsPass>();
}
