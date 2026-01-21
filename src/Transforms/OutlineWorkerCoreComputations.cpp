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

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        OpBuilder builder(module.getContext());

        // We collect loops first to avoid iterator invalidation during modification
        SmallVector<scf::ForOp> loopsToOutline;

        // Walk to find innermost loops
        module.walk([&](scf::ForOp forOp) {
            bool hasNestedLoop = false;
            forOp.getBody()->walk([&](scf::ForOp nested) { hasNestedLoop = true; });
            // Only outline if it's the innermost loop
            if (!hasNestedLoop)
            {
                loopsToOutline.push_back(forOp);
            }
        });

        // llvm::outs() << "Found " << loopsToOutline.size() << " innermost loops to outline.\n";
        // for (auto forOp : loopsToOutline)
        // {
        //     llvm::outs() << "Outlining loop:\n";
        //     forOp.print(llvm::outs());
        //     llvm::outs() << "\n";
        // }

        int kernelId = 0;

        for (scf::ForOp forOp : loopsToOutline)
        {
            Block *bodyBlock = forOp.getBody();
            Operation *yieldOp = bodyBlock->getTerminator();

            // 1. Identify Operations to Move vs. Stay
            llvm::SetVector<Operation *> opsToStay;
            llvm::SetVector<Operation *> opsToMove;

            for (Operation &op : *bodyBlock)
            {
                if (&op == yieldOp)
                {
                    opsToStay.insert(&op);
                    continue;
                }

                // We want Views and Casts to stay so the kernel gets "Tiles"
                if (isa<memref::SubViewOp, memref::CastOp>(op))
                {
                    opsToStay.insert(&op);
                }
                else
                {
                    // Default: Assume everything else moves (Compute, Alloc, Fill)
                    opsToMove.insert(&op);
                }
            }

            // If an op we planned to MOVE is used by an op that must STAY,
            // we must force it to STAY as well.
            // (e.g., affine.min is used by subview -> affine.min must stay)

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
                        bool userIsStaying = (user->getBlock() == bodyBlock) && opsToStay.count(user);

                        if (userIsStaying)
                        {
                            toTransfer.push_back(movingOp);
                            changed = true;
                            break; // Stop checking users for this op, it's already caught
                        }
                    }
                }

                for (Operation *op : toTransfer)
                {
                    opsToMove.remove(op);
                    opsToStay.insert(op);
                }
            }

            // 2. Identify Captures
            // A "capture" is any value used inside the block but defined outside it.
            // This includes the BlockArguments of the loop itself (IV, iter_args).
            llvm::SetVector<Value> captures;

            // Helper: Check if a value is defined strictly inside the hierarchy of opsToMove
            auto isDefinedInside = [&](Value v) -> bool {
                // 1. Block Argument? (e.g. linalg inner block args)
                if (auto blockArg = dyn_cast<BlockArgument>(v))
                {
                    Operation *parentOp = blockArg.getOwner()->getParentOp();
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

            for (Operation *op : opsToMove)
            {
                // Recursively walk to find ALL uses, including in nested regions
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

            // 3. Create Kernel Function
            SmallVector<Type> argTypes;
            for (Value v : captures)
                argTypes.push_back(v.getType());

            std::string funcName = "worker_kernel_" + std::to_string(kernelId++);

            // Insert function at Module level
            OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(module.getBody());

            auto kernelFunc = builder.create<func::FuncOp>(forOp.getLoc(), funcName,
                                                           FunctionType::get(builder.getContext(), argTypes, {}));
            kernelFunc.setPrivate();

            // 4. Move Logic to Kernel
            Block *entryBlock = kernelFunc.addEntryBlock();
            IRMapping mapping; // Rename BlockAndValueMapping -> IRMapping if needed

            // Map captures to function arguments
            for (auto [capture, arg] : llvm::zip(captures, entryBlock->getArguments()))
            {
                mapping.map(capture, arg);
            }

            builder.setInsertionPointToEnd(entryBlock);
            for (Operation &op : *bodyBlock)
            {
                // Only clone the ops we decided to move
                if (opsToMove.count(&op))
                {
                    builder.clone(op, mapping);
                }
            }
            builder.create<func::ReturnOp>(forOp.getLoc());

            // 5. Replace Body with Call
            // We strip the body block down to just the YieldOp, then insert the Call before it.

            // We need to place the call AFTER all its dependencies (captures)
            // that are defined in this block.

            Operation *latestDependency = nullptr;

            for (Value capture : captures)
            {
                if (Operation *defOp = capture.getDefiningOp())
                {
                    // Check if this definition is inside our current body block
                    if (defOp->getBlock() == bodyBlock)
                    {
                        // We need the call to happen AFTER this op.
                        // Find the physically last dependency in the block.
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
                // If no captures are defined in this block (e.g. only function args used),
                // we preserve the original execution order by inserting where the
                // first moved op was.
                Operation *firstMovedOp = nullptr;
                for (Operation &op : *bodyBlock)
                {
                    if (opsToMove.count(&op))
                    {
                        firstMovedOp = &op;
                        break;
                    }
                }

                if (firstMovedOp)
                {
                    builder.setInsertionPoint(firstMovedOp);
                }
                else
                {
                    // Fallback for empty bodies, insert at end
                    builder.setInsertionPoint(yieldOp);
                }
            }

            // Create the Call
            builder.create<func::CallOp>(forOp.getLoc(), kernelFunc, captures.getArrayRef());

            // Safe Erase: Reverse order to handle dependencies between moved ops
            SmallVector<Operation *> toErase = opsToMove.takeVector();
            for (Operation *op : llvm::reverse(toErase))
            {
                op->erase();
            }
        }
    }
};

} // namespace

std::unique_ptr<Pass> mlir::multivic::createOutlineWorkerCoreComputationsPass()
{
    return std::make_unique<OutlineWorkerCoreComputationsPass>();
}
