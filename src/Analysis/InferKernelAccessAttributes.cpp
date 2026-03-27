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

            // 5. Fallback for Unknowns (Conservative)
            isRead = true;
            isWritten = true;
        }
    }

    // Helper to find the underlying allocation looking through Views/Casts
    memref::AllocOp getUnderlyingAlloc(Value val)
    {
        while (val)
        {
            if (auto alloc = val.getDefiningOp<memref::AllocOp>())
                return alloc;

            if (auto view = val.getDefiningOp<memref::SubViewOp>())
            {
                val = view.getSource();
                continue;
            }
            if (auto cast = val.getDefiningOp<memref::CastOp>())
            {
                val = cast.getSource();
                continue;
            }
            // Not an alloc or view chain we recognize
            return nullptr;
        }
        return nullptr;
    }

    bool isScratchpadBuffer(Value val, SymbolTable &symbolTable)
    {
        for (Operation *user : val.getUsers())
        {
            // 1. Allowed: Dealloc
            if (isa<memref::DeallocOp>(user))
                continue;

            // 2. Allowed: Views/Casts (Recurse down)
            if (isa<memref::SubViewOp, memref::CastOp>(user))
            {
                // Check all results of this view
                for (Value res : user->getResults())
                {
                    if (!isScratchpadBuffer(res, symbolTable))
                    {
                        return false; // Found a bad usage downstream
                    }
                }
                continue;
            }

            // 3. Allowed: Call to a Worker Kernel
            if (auto call = dyn_cast<func::CallOp>(user))
            {
                // Check if callee is marked as worker
                auto callee = symbolTable.lookup<func::FuncOp>(call.getCallee());
                if (callee && callee->hasAttr("multivic.worker_kernel"))
                {
                    continue; // This is a valid kernel usage
                }
            }

            // 4. Everything else is FORBIDDEN (Load, Store, Copy, Host Call)
            // If we hit this, the host is reading/writing this buffer directly.
            return false;
        }
        return true;
    }

    void runOnOperation() override
    {
        MLIRContext *context = &getContext();
        ModuleOp module = getOperation();
        SymbolTable symbolTable(module);

        DenseMap<func::FuncOp, SmallVector<std::string>> kernelUsageMap;

        module.walk([&](func::FuncOp funcOp) {
            // Only process kernel functions.
            if (!funcOp->hasAttr("multivic.worker_kernel"))
                return;

            // Iterate over each argument
            for (auto arg : funcOp.getArguments())
            {
                // Don't need to analyze scalar arguments, passed by value, no allocation necessary
                if (!isa<MemRefType>(arg.getType()))
                {
                    kernelUsageMap[funcOp].push_back("scalar");
                    continue;
                }

                if (funcOp.getArgAttr(arg.getArgNumber(), "multivic.access"))
                    continue; // Skip already annotated arguments

                bool isRead = false;
                bool isWritten = false;
                SmallPtrSet<Value, 4> visited;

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
                else if (isRead)
                {
                    // Default to read if only read or no uses found
                    accessMode = "read";
                }
                else
                {
                    accessMode = "none"; // Should not happen, but be explicit
                }

                kernelUsageMap[funcOp].push_back(accessMode.str());
            }
        });

        // Analyse Call Sites (scratch detection): A variable is scratch if it is only used within the kernel
        module.walk([&](func::CallOp callOp) {
            auto callee = symbolTable.lookup<func::FuncOp>(callOp.getCallee());
            if (!callee || !callee->hasAttr("multivic.worker_kernel"))
            {
                return;
            }

            for (unsigned i = 0; i < callOp.getNumOperands(); ++i)
            {
                Value arg = callOp.getOperand(i);

                // 1. Trace back to the Alloc
                memref::AllocOp allocOp = getUnderlyingAlloc(arg);

                // If it doesn't come from a local alloc (e.g., comes from function arg),
                // it's not a scratchpad.
                if (!allocOp)
                {
                    continue;
                }

                // 2. Check strict usage rules
                // We check the AllocOp result itself.
                // This validates ALL uses of the buffer in the entire function scope.
                if (isScratchpadBuffer(allocOp.getResult(), symbolTable))
                {
                    // It is a scratchpad!
                    // We modify the map. Note: This applies to the Kernel Function globally.
                    // If arg 3 is scratch for one call, it must be scratch for all calls
                    // (which is true in SPMD tiling).
                    kernelUsageMap[callee][i] = "scratch";
                }
            }
        });

        for (const auto &entry : kernelUsageMap)
        {
            func::FuncOp funcOp = entry.first;
            const SmallVector<std::string> &accessModes = entry.second;

            for (unsigned i = 0; i < accessModes.size(); ++i)
            {
                funcOp.setArgAttr(i, "multivic.access", StringAttr::get(context, accessModes[i]));
            }
        }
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
