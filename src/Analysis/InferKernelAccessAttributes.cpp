#include "multivic/Analysis/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_INFERKERNELACCESSATTRIBUTESPASS
#include "multivic/Analysis/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
struct InferKernelAccessAttributesPass
    : public multivic::impl::InferKernelAccessAttributesPassBase<InferKernelAccessAttributesPass>
{
    using Base = multivic::impl::InferKernelAccessAttributesPassBase<InferKernelAccessAttributesPass>;
    using Base::Base;

    void checkUsage(Value val, bool &isRead, bool &isWritten, SmallPtrSetImpl<Value> &visited)
    {
        if (!visited.insert(val).second)
            return; // Break cycles

        for (Operation *user : val.getUsers())
        {
            // 1. Transparent Ops: Recurse
            if (isa<memref::CastOp, memref::SubViewOp>(user))
            {
                for (Value result : user->getResults())
                {
                    checkUsage(result, isRead, isWritten, visited);
                }
                continue;
            }

            // 2. Linalg Ops
            else if (auto linalgOp = dyn_cast<linalg::LinalgOp>(user))
            {
                // Check Inputs
                for (Value in : linalgOp.getDpsInputs())
                {
                    if (in == val)
                        isRead = true;
                }
                // Check Outputs
                for (OpOperand &outOperand : linalgOp.getDpsInitsMutable())
                {
                    if (outOperand.get() == val)
                    {
                        isWritten = true;
                        if (linalgOp.payloadUsesValueFromOperand(&outOperand))
                        {
                            isRead = true;
                        }
                    }
                }
                continue;
            }

            // 3. Copy Ops
            else if (auto copyOp = dyn_cast<memref::CopyOp>(user))
            {
                if (copyOp.getSource() == val)
                    isRead = true;
                if (copyOp.getTarget() == val)
                    isWritten = true;
                continue;
            }

            // 4. Load/Store/Call
            else if (isa<memref::LoadOp>(user))
            {
                isRead = true;
                continue;
            }
            else if (isa<memref::StoreOp>(user))
            {
                isWritten = true;
                continue;
            }
            // 5. For every other use assume worst case read and write
            else
            {
                isRead = true;
                isWritten = true;
                continue;
            }
        }
    }

    void runOnOperation() override
    {
        MLIRContext *context = &getContext();
        ModuleOp module = getOperation();

        module.walk([&](func::FuncOp funcOp) {
            // Only process kernel functions.
            if (!funcOp->hasAttr("multivic.worker_kernel"))
                return;

            // Iterate over each argument
            for (auto arg : funcOp.getArguments())
            {
                bool isRead = false;
                bool isWritten = false;
                SmallPtrSet<Value, 4> visited;

                if (funcOp.getArgAttr(arg.getArgNumber(), "multivic.access"))
                    continue; // Skip already annotated arguments

                checkUsage(arg, isRead, isWritten, visited);

                // Set attributes based on analysis
                StringRef accessMode;
                if (isRead && isWritten)
                {
                    accessMode = "read_write";
                }
                else if (isWritten)
                {
                    accessMode = "write";
                }
                else
                {
                    // Default to read if only read or no uses found
                    accessMode = "read";
                }

                // Update the attribute
                funcOp.setArgAttr(arg.getArgNumber(), "multivic.access", StringAttr::get(context, accessMode));
            }
        });
    }
};
} // anonymous namespace

namespace mlir::multivic
{
std::unique_ptr<Pass> createInferKernelAccessAttributesPass()
{
    return std::make_unique<InferKernelAccessAttributesPass>();
}
} // namespace mlir::multivic
