#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

using namespace mlir;

namespace mlir::multivic
{
#define GEN_PASS_DEF_INSERTGEM5PROFILINGHOOKS
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

namespace
{
struct InsertGem5ProfilingHooksPass : public multivic::impl::InsertGem5ProfilingHooksBase<InsertGem5ProfilingHooksPass>
{
    using Base = multivic::impl::InsertGem5ProfilingHooksBase<InsertGem5ProfilingHooksPass>;
    using Base::Base;

    // Helper Function, to declare functions if not delared
    void declareFunctionIfNotExists(ModuleOp module, StringRef functionName, LLVM::LLVMFunctionType functionType)
    {
        if (!module.lookupSymbol<LLVM::LLVMFuncOp>(functionName))
        {
            OpBuilder builder(module.getBodyRegion());
            builder.create<LLVM::LLVMFuncOp>(module.getLoc(), functionName, functionType);
        }
    }

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        MLIRContext *context = &getContext();
        OpBuilder builder(module.getContext());

        // Search all relevant calls
        SmallVector<LLVM::CallOp> launch_kernel_calls;
        SmallVector<LLVM::CallOp> wait_calls;
        module.walk([&](LLVM::CallOp callOp) {
            LLVM::LLVMFuncOp calledFunc = module.lookupSymbol<LLVM::LLVMFuncOp>(callOp.getCallee().value());

            if (calledFunc && (calledFunc.getName() == "launch_kernel"))
            {
                launch_kernel_calls.push_back(callOp);
            }
            else if (calledFunc && (calledFunc.getName() == "wait_for_kernel_completion"))
            {
                wait_calls.push_back(callOp);
            }
        });

        if (launch_kernel_calls.empty() && wait_calls.empty())
            return; // No launch_kernel calls found, nothing to do

        // Declare gem5_dump_stats with signature: void(i64, i64)
        auto i64Type = IntegerType::get(context, 64);
        auto voidType = LLVM::LLVMVoidType::get(context);

        auto dumpFunctionType = LLVM::LLVMFunctionType::get(voidType, {i64Type, i64Type});

        declareFunctionIfNotExists(module, "m5_dump_stats", dumpFunctionType);

        // Insert gem5 dump stats before and after each launch_kernel call
        for (auto call : launch_kernel_calls)
        {
            // Create constant arguments (0, 0)
            builder.setInsertionPoint(call);
            auto zero = builder.create<LLVM::ConstantOp>(call->getLoc(), i64Type, builder.getI64IntegerAttr(0));
            builder.create<LLVM::CallOp>(call->getLoc(), TypeRange{}, "m5_dump_stats", ValueRange{zero, zero});

            // Insert after the launch_kernel call
            // builder.setInsertionPointAfter(call);
            // auto zero2 = builder.create<LLVM::ConstantOp>(call->getLoc(), i64Type,
            // builder.getI64IntegerAttr(0)); builder.create<LLVM::CallOp>(call->getLoc(), TypeRange{},
            // "m5_dump_stats", ValueRange{zero2, zero2});
        }

        // Insert gem5 dump stats before and after each wait call
        for (auto call : wait_calls)
        {
            // Create constant arguments (0, 0)
            builder.setInsertionPoint(call);
            auto zero = builder.create<LLVM::ConstantOp>(call->getLoc(), i64Type, builder.getI64IntegerAttr(0));
            builder.create<LLVM::CallOp>(call->getLoc(), TypeRange{}, "m5_dump_stats", ValueRange{zero, zero});

            // Insert after the wait call
            builder.setInsertionPointAfter(call);
            builder.create<LLVM::CallOp>(call->getLoc(), TypeRange{}, "m5_dump_stats", ValueRange{zero, zero});
        }
    }
};
} // namespace

namespace mlir::multivic
{
std::unique_ptr<Pass> createInsertGem5ProfilingHooksPass()
{
    return std::make_unique<InsertGem5ProfilingHooksPass>();
}
} // namespace mlir::multivic
