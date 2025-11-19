#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_INSERTEXPLICITDATAMOVEMENTS
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
struct InsertExplicitDataMovementsPass
    : public multivic::impl::InsertExplicitDataMovementsBase<InsertExplicitDataMovementsPass>
{
    using Base = multivic::impl::InsertExplicitDataMovementsBase<InsertExplicitDataMovementsPass>;

    // Inherit constructors from the base class
    using Base::Base;

    void runOnOperation() override
    {
        func::FuncOp funcOp = getOperation();
        ModuleOp module = funcOp->getParentOfType<ModuleOp>();

        // Find all worker core kernel calls
        std::vector<func::CallOp> workerCoreCalls;
        funcOp.walk([&](func::CallOp callOp) {
            auto callee = module.lookupSymbol<func::FuncOp>(callOp.getCallee());
            if (callee && callee->hasAttr("multivic.worker_kernel"))
            {
                workerCoreCalls.push_back(callOp);
            }
        });

        for (auto callOp : workerCoreCalls)
        {
            OpBuilder builder(callOp);
            Location loc = callOp.getLoc();

            SmallVector<Value> scratchpadBuffers;
            SmallVector<Value> originalAllocs;

            // Allocate buffers in the scratchpad
            // TODO maybe replace attribute with custom op multivic.alloc_scratchpad
            for (Value operand : callOp.getOperands())
            {
                auto stridedType = cast<MemRefType>(operand.getType());

                auto allocType = MemRefType::get(stridedType.getShape(), stridedType.getElementType());

                // Alloc operation
                auto allocOp = builder.create<memref::AllocOp>(loc, allocType);
                // TODO replace with enum attribute, define custom dialect for that in tablegen
                allocOp->setAttr("multivic.memory_region", builder.getStringAttr("scratchpad"));

                originalAllocs.push_back(allocOp.getResult());

                Value castedAlloc = builder.create<memref::CastOp>(loc, stridedType, allocOp.getResult());
                scratchpadBuffers.push_back(castedAlloc);

                // Copy from original buffer to scratchpad buffer
                builder.create<memref::CopyOp>(loc, operand, allocOp.getResult());
            }

            // Create new call operation with scratchpad buffers as operands
            auto newCallOp =
                builder.create<func::CallOp>(loc, callOp.getCallee(), callOp.getResultTypes(), scratchpadBuffers);

            builder.setInsertionPointAfter(newCallOp);

            // Copy back results from scratchpad buffers to original buffers
            for (auto [originalResult, newResult] : llvm::zip(callOp.getOperands(), scratchpadBuffers))
            {
                builder.create<memref::CopyOp>(loc, newResult, originalResult);
            }

            // Deallocate scratchpad buffers
            for (Value buffer : scratchpadBuffers)
            {
                // Find the original alloc op to add the attribute to the dealloc
                auto allocOp = buffer.getDefiningOp<memref::AllocOp>();
                auto deallocOp = builder.create<memref::DeallocOp>(loc, buffer);
                // TODO replace with enum attribute, define custom dialect for that in tablegen
                if (allocOp && allocOp->hasAttr("multivic.memory_region"))
                {
                    deallocOp->setAttr("multivic.memory_region", allocOp->getAttr("multivic.memory_region"));
                }
            }

            // // Erase the original call operation
            callOp->replaceAllUsesWith(newCallOp);
            callOp.erase();
        }
    }
};
} // namespace

std::unique_ptr<Pass> mlir::multivic::createInsertExplicitDataMovementsPass()
{
    return std::make_unique<InsertExplicitDataMovementsPass>();
}
