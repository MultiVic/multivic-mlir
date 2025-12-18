#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_LOWERWORKERCALLSTOLAUNCHCOMMANDS
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
struct LowerWorkerCallsToLaunchCommandsPass
    : public multivic::impl::LowerWorkerCallsToLaunchCommandsBase<LowerWorkerCallsToLaunchCommandsPass>
{
    using Base = multivic::impl::LowerWorkerCallsToLaunchCommandsBase<LowerWorkerCallsToLaunchCommandsPass>;
    using Base::Base;

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        MLIRContext *context = module.getContext();
        OpBuilder builder(context);

        Type i16Type = IntegerType::get(context, 16);
        Type i32Type = IntegerType::get(context, 32);
        Type ptrType = LLVM::LLVMPointerType::get(context);
        Type voidType = LLVM::LLVMVoidType::get(context);

        // Find the launch_kernel function declaration, or create it if it doesn't exist
        if (!module.lookupSymbol<LLVM::LLVMFuncOp>("launch_kernel"))
        {
            OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(module.getBody());
            builder.create<LLVM::LLVMFuncOp>(
                module.getLoc(), "launch_kernel",
                LLVM::LLVMFunctionType::get(voidType, {i32Type, ptrType, i32Type, i16Type}));
        }

        // Iterate over all LLVM::CallOp in the module
        module.walk([&](LLVM::CallOp callOp) {
            auto idAttr = callOp->getAttrOfType<IntegerAttr>("multivic.kernel_id");
            if (!idAttr)
                return; // Not a kernel function call

            int32_t kernelId = idAttr.getInt();
            builder.setInsertionPoint(callOp);
            Location loc = callOp.getLoc();

            OperandRange args = callOp.getOperands();

            // Create struct type, exactly as the types appear in the call
            SmallVector<Type> fieldTypes;
            for (Value arg : args)
            {
                fieldTypes.push_back(arg.getType());
            }
            Type packedStructType = LLVM::LLVMStructType::getLiteral(context, fieldTypes);

            // Allocate stack memory for the struct
            Value one = builder.create<LLVM::ConstantOp>(loc, i32Type, builder.getI32IntegerAttr(1));
            Value structPtr = builder.create<LLVM::AllocaOp>(loc, ptrType, packedStructType, one, /*alignment*/ 4);

            // Store each argument into the struct
            for (size_t i = 0; i < args.size(); ++i)
            {
                Value gep = builder.create<LLVM::GEPOp>(loc, ptrType, packedStructType, structPtr,
                                                        ArrayRef<LLVM::GEPArg>{0, static_cast<int32_t>(i)});
                builder.create<LLVM::StoreOp>(loc, args[i], gep);
            }

            // Calculate size of the pointer
            Value nullPtr = builder.create<LLVM::ZeroOp>(loc, ptrType);
            Value sizeGep =
                builder.create<LLVM::GEPOp>(loc, ptrType, packedStructType, nullPtr, ArrayRef<LLVM::GEPArg>{1});

            Value sizeBytesLong = builder.create<LLVM::PtrToIntOp>(loc, i32Type, sizeGep);

            int64_t coreId = 0;
            if (callOp->hasAttr("multivic.worker_core_id"))
            {
                coreId = callOp->getAttrOfType<IntegerAttr>("multivic.worker_core_id").getInt();
            }

            Value coreIdVal = builder.create<LLVM::ConstantOp>(loc, i16Type, builder.getI16IntegerAttr(coreId));
            // Call launch_kernel
            Value kernelIdVal = builder.create<LLVM::ConstantOp>(loc, i32Type, kernelId);

            builder.create<LLVM::CallOp>(loc, TypeRange{}, "launch_kernel",
                                         ValueRange{kernelIdVal, structPtr, sizeBytesLong, coreIdVal});

            // Erase the original call
            callOp.erase();
        });

        // Erase all kernel stub functions that are no longer used
        SmallVector<LLVM::LLVMFuncOp> stubsToErase;

        module.walk([&](LLVM::LLVMFuncOp funcOp) {
            if (funcOp->hasAttr("multivic.kernel_stub"))
            {
                stubsToErase.push_back(funcOp);
            }
        });

        for (auto funcOp : stubsToErase)
        {
            // Safety check: only erase if we successfully replaced all calls
            if (funcOp.use_empty())
            {
                funcOp.erase();
            }
        }
    }
};
} // namespace

namespace mlir::multivic
{
std::unique_ptr<Pass> createLowerWorkerCallsToLaunchCommandsPass()
{
    return std::make_unique<LowerWorkerCallsToLaunchCommandsPass>();
}
} // namespace mlir::multivic
