#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/SCF/IR/SCF.h"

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
            //
            if (isa<memref::SubViewOp, memref::CastOp>(op))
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

    llvm::SetVector<Value> identifyCaptures(const llvm::SetVector<Operation *> &opsToMove, Block *bodyBlock)
    {
        llvm::SetVector<Value> captures;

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

        //
        for (Operation *op : opsToMove)
        {
            op->walk([&](Operation *nestedOp) {
                for (Value operand : nestedOp->getOperands())
                {
                    if (!isDefinedInside(operand))
                    {
                        captures.insert(operand);
                    }
                }
            });
        }

        return captures;
    }

    func::FuncOp createKernelFunction(ModuleOp module, StringRef funcName, const llvm::SetVector<Value> &captures,
                                      const llvm::SetVector<Operation *> &opsToMove)
    {
        OpBuilder builder(module.getContext());

        // 1. Define Signature
        SmallVector<Type> argTypes;
        for (Value v : captures)
            argTypes.push_back(v.getType());

        // 2. Insert Function
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(module.getBody());

        auto kernelFunc = builder.create<func::FuncOp>(module.getLoc(), funcName,
                                                       FunctionType::get(module.getContext(), argTypes, {}));
        kernelFunc.setPrivate();

        // 3. Clone Logic
        Block *entryBlock = kernelFunc.addEntryBlock();
        IRMapping mapping;

        for (auto [capture, arg] : llvm::zip(captures, entryBlock->getArguments()))
        {
            mapping.map(capture, arg);
        }

        builder.setInsertionPointToEnd(entryBlock);
        for (Operation *op : opsToMove) // SetVector preserves insertion order!
        {
            builder.clone(*op, mapping);
        }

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

        // 2. Create Call
        builder.create<func::CallOp>(block->getParentOp()->getLoc(), kernelFunc, captures.getArrayRef());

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
            llvm::SetVector<Value> captures = identifyCaptures(opsToMove, bodyBlock);

            // Phase 3: Create Kernel
            std::string funcName = "worker_kernel_" + std::to_string(kernelId++);
            func::FuncOp kernelFunc = createKernelFunction(module, funcName, captures, opsToMove);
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
