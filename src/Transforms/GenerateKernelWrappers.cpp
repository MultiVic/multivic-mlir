#include "multivic/Transforms/Passes.h"

#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_GENERATEKERNELWRAPPERS
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
struct GenerateKernelWrappersPass : public multivic::impl::GenerateKernelWrappersBase<GenerateKernelWrappersPass>
{
    using Base = multivic::impl::GenerateKernelWrappersBase<GenerateKernelWrappersPass>;
    using Base::Base;

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        MLIRContext *context = &getContext();
        OpBuilder builder(module.getContext());

        // Collect all kernels sorted by their IDs
        std::map<int32_t, LLVM::LLVMFuncOp> kernelMap;
        int32_t maxKernelId = -1;

        module.walk([&](LLVM::LLVMFuncOp funcOp) {
            if (auto kernelIdAttr = funcOp->getAttrOfType<IntegerAttr>("multivic.kernel_id"))
            {
                int32_t kernelId = kernelIdAttr.getInt();
                kernelMap[kernelId] = funcOp;
                if (kernelId > maxKernelId)
                    maxKernelId = kernelId;
            }
        });

        if (maxKernelId < 0)
            return; // No kernels found

        int32_t numKernels = maxKernelId + 1;
        std::vector<std::string> wrapperNames(numKernels);

        // Helper types
        Type voidType = LLVM::LLVMVoidType::get(context);
        Type ptrType = LLVM::LLVMPointerType::get(context);
        Type i32Type = IntegerType::get(context, 32);

        // Determine the bitwidth for address operations based on the option
        unsigned addressBitwidth = this->indexBitwidth;
        if (addressBitwidth == 0)
            addressBitwidth = 64; // Default to 64 if not specified
        Type addressIntType =
            IntegerType::get(context, addressBitwidth); // Generate wrapper functions for each kernel ID
        for (auto [kernelId, funcOp] : kernelMap)
        {
            std::string wrapperName = (funcOp.getName() + "_wrapper").str();
            wrapperNames[kernelId] = wrapperName;

            builder.setInsertionPointAfter(funcOp);

            // Wrapper signature void wrapper(void *packed_args)
            auto wrapperFuncType = LLVM::LLVMFunctionType::get(voidType, {ptrType});
            auto wrapperFunc = builder.create<LLVM::LLVMFuncOp>(funcOp.getLoc(), wrapperName, wrapperFuncType);

            Block *entryBlock = wrapperFunc.addEntryBlock(builder);
            builder.setInsertionPointToStart(entryBlock);

            Value packedArgsVoidPtr = entryBlock->getArgument(0);

            // Create a struct representing the packed arguments
            SmallVector<Type> argTypes(funcOp.getArgumentTypes());

            Type packedStructType = LLVM::LLVMStructType::getLiteral(context, argTypes);

            Value structPtr = packedArgsVoidPtr;

            // Address of D-SPM in different address spaces. Used for adress remapping
            // TODO hardcoded here, should be obtained from target info later
            // Won't work with multiple different worker cores anyways
            const uint32_t globalBase = 0x20010000;
            const uint32_t localBase = 0x80010000;
            const int32_t offset = globalBase - localBase;

            // Unpack arguments
            SmallVector<Value> unpackedArgs;
            for (size_t i = 0; i < argTypes.size(); ++i)
            {
                Value fieldPtr = builder.create<LLVM::GEPOp>(funcOp.getLoc(), ptrType, packedStructType, structPtr,
                                                             ArrayRef<LLVM::GEPArg>{0, static_cast<int32_t>(i)});

                // Load the value
                Value argValue = builder.create<LLVM::LoadOp>(funcOp.getLoc(), argTypes[i], fieldPtr);

                // Address translation global address space -> worker local address space
                if (isa<LLVM::LLVMPointerType>(argTypes[i]))
                {
                    // Cast to integer
                    Value intPtrValue = builder.create<LLVM::PtrToIntOp>(funcOp.getLoc(), addressIntType, argValue);
                    // Subtract offset
                    Value offsetValue = builder.create<LLVM::ConstantOp>(
                        funcOp.getLoc(), addressIntType, builder.getIntegerAttr(addressIntType, offset));
                    Value localIntPtrValue = builder.create<LLVM::SubOp>(funcOp.getLoc(), intPtrValue, offsetValue);
                    // Cast back to pointer
                    argValue = builder.create<LLVM::IntToPtrOp>(funcOp.getLoc(), argTypes[i], localIntPtrValue);
                }

                unpackedArgs.push_back(argValue);
            }

            // Call the original kernel
            // auto symbolRef = SymbolRefAttr::get(context, funcOp.getName());
            builder.create<LLVM::CallOp>(funcOp.getLoc(), funcOp, unpackedArgs);
            builder.create<LLVM::ReturnOp>(funcOp.getLoc(), ValueRange{});
        }
        // Generate global table: const void (*kernel_table[]) = { &wrapper0, &wrapper1, ... };
        builder.setInsertionPointToStart(module.getBody());

        Type arrayType = LLVM::LLVMArrayType::get(ptrType, numKernels);
        auto kernelTable = builder.create<LLVM::GlobalOp>(module.getLoc(), arrayType, /*isConstant=*/true,
                                                          LLVM::Linkage::External, "kernel_table", Attribute());

        Region &region = kernelTable.getInitializerRegion();
        Block *block = builder.createBlock(&region);

        Value tableValue = builder.create<LLVM::UndefOp>(module.getLoc(), arrayType);

        for (int32_t i = 0; i < numKernels; ++i)
        {
            Value funcPtr;
            if (!wrapperNames[i].empty())
            {
                funcPtr = builder.create<LLVM::AddressOfOp>(module.getLoc(), ptrType, wrapperNames[i]);
            }
            else
            {
                // Null pointer for missing kernels
                funcPtr = builder.create<LLVM::ZeroOp>(module.getLoc(), ptrType);
            }

            tableValue =
                builder.create<LLVM::InsertValueOp>(module.getLoc(), tableValue, funcPtr, ArrayRef<int64_t>{i});
        }

        builder.create<LLVM::ReturnOp>(module.getLoc(), tableValue);

        // Generate Global Size: const uint32_t kernel_table_size = N;
        builder.setInsertionPointAfter(kernelTable);
        builder.create<LLVM::GlobalOp>(module.getLoc(), i32Type, /*isConstant=*/true, LLVM::Linkage::External,
                                       "kernel_table_size", builder.getI32IntegerAttr(numKernels));
    }
};
} // namespace

namespace mlir::multivic
{
std::unique_ptr<Pass> createGenerateKernelWrappersPass()
{
    return std::make_unique<GenerateKernelWrappersPass>();
}
} // namespace mlir::multivic
