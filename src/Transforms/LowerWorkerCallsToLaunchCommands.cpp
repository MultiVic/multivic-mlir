#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "llvm/ADT/DenseMap.h"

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
        Type i8Type = IntegerType::get(context, 8);

        // Find the launch_kernel function declaration, or create it if it doesn't exist
        if (!module.lookupSymbol<LLVM::LLVMFuncOp>("launch_kernel"))
        {
            OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(module.getBody());
            builder.create<LLVM::LLVMFuncOp>(
                module.getLoc(), "launch_kernel",
                LLVM::LLVMFunctionType::get(voidType, {i32Type, ptrType, i32Type, i16Type}));
        }

        // Map from parent function to shared kernel args buffer
        llvm::DenseMap<LLVM::LLVMFuncOp, Value> functionToArgsBuffer;

        // First pass: collect all kernel calls and group by parent function
        llvm::DenseMap<LLVM::LLVMFuncOp, SmallVector<LLVM::CallOp>> functionToKernelCalls;
        module.walk([&](LLVM::CallOp callOp) {
            if (callOp->getAttrOfType<IntegerAttr>("multivic.kernel_id"))
            {
                auto parentFunc = callOp->getParentOfType<LLVM::LLVMFuncOp>();
                if (parentFunc)
                {
                    functionToKernelCalls[parentFunc].push_back(callOp);
                }
            }
        });

        // Second pass: allocate shared buffer at function entry for functions with kernel calls
        for (auto &[funcOp, kernelCalls] : functionToKernelCalls)
        {
            if (kernelCalls.empty())
                continue;

            // Insert allocation at the beginning of the function
            Block &entryBlock = funcOp.getBody().front();
            OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointToStart(&entryBlock);

            Location loc = funcOp.getLoc();

            // Allocate a fixed-size buffer: 512 bytes (matches CommandInterface total size)
            // This is enough for any kernel args (max 496 bytes in args_buffer)
            Type arrayType = LLVM::LLVMArrayType::get(i8Type, 512);
            Value one = builder.create<LLVM::ConstantOp>(loc, i32Type, builder.getI32IntegerAttr(1));
            Value argsBuffer = builder.create<LLVM::AllocaOp>(loc, ptrType, arrayType, one, /*alignment*/ 4);

            functionToArgsBuffer[funcOp] = argsBuffer;
        }

        // Third pass: transform kernel calls to use shared buffer
        for (auto &[funcOp, kernelCalls] : functionToKernelCalls)
        {
            Value argsBuffer = functionToArgsBuffer[funcOp];

            for (LLVM::CallOp callOp : kernelCalls)
            {
                auto kernelIdAttr = callOp->getAttrOfType<IntegerAttr>("multivic.kernel_id");
                int32_t kernelId = kernelIdAttr.getInt();

                builder.setInsertionPoint(callOp);
                Location loc = callOp.getLoc();

                OperandRange args = callOp.getOperands();

                int64_t coreId = 0;
                if (callOp->hasAttr("multivic.worker_core_id"))
                {
                    coreId = callOp->getAttrOfType<IntegerAttr>("multivic.worker_core_id").getInt();
                }

                // Create struct type, exactly as the types appear in the call
                SmallVector<Type> fieldTypes;
                for (Value arg : args)
                {
                    fieldTypes.push_back(arg.getType());
                }
                Type packedStructType = LLVM::LLVMStructType::getLiteral(context, fieldTypes);

                // Use the shared buffer (cast to the specific struct type for this kernel)
                Value structPtr = argsBuffer;

                // Offset between global and local address space (offset = local_spm_start - global_spm_start)
                const int32_t addressOffset = this->dSPMLocalAddresses[coreId] - this->dSPMGlobalAddresses[coreId];
                auto addrIntType = IntegerType::get(context, this->indexBitwidth);

                // Store each argument into the struct
                for (size_t i = 0; i < args.size(); ++i)
                {
                    Value gep = builder.create<LLVM::GEPOp>(loc, ptrType, packedStructType, structPtr,
                                                            ArrayRef<LLVM::GEPArg>{0, static_cast<int32_t>(i)});

                    Value argVal = args[i];

                    // Translate pointers into local address space
                    if (isa<LLVM::LLVMPointerType>(args[i].getType()))
                    {
                        // Assume the pointer is currently in global address space
                        // Convert to integer
                        Value addrInt = builder.create<LLVM::PtrToIntOp>(loc, addrIntType, argVal);
                        Value offsetVal = builder.create<LLVM::ConstantOp>(
                            loc, addrIntType, builder.getIntegerAttr(addrIntType, addressOffset));
                        Value localPtrInt = builder.create<LLVM::AddOp>(loc, addrIntType, addrInt, offsetVal);

                        // Convert back to pointer
                        argVal = builder.create<LLVM::IntToPtrOp>(loc, argVal.getType(), localPtrInt);
                    }

                    builder.create<LLVM::StoreOp>(loc, argVal, gep);
                }

                // Calculate size of the struct
                Value nullPtr = builder.create<LLVM::ZeroOp>(loc, ptrType);
                Value sizeGep =
                    builder.create<LLVM::GEPOp>(loc, ptrType, packedStructType, nullPtr, ArrayRef<LLVM::GEPArg>{1});

                Value sizeBytesLong = builder.create<LLVM::PtrToIntOp>(loc, i32Type, sizeGep);

                Value coreIdVal = builder.create<LLVM::ConstantOp>(loc, i16Type, builder.getI16IntegerAttr(coreId));
                // Call launch_kernel
                Value kernelIdVal = builder.create<LLVM::ConstantOp>(loc, i32Type, kernelId);

                builder.create<LLVM::CallOp>(loc, TypeRange{}, "launch_kernel",
                                             ValueRange{kernelIdVal, structPtr, sizeBytesLong, coreIdVal});

                // Erase the original call
                callOp.erase();
            }
        }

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
