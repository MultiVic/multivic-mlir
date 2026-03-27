#include "multivic/Conversion/Passes.h"

#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/LoweringOptions.h"
#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_CONVERTMULTIVICTOLLVM
#include "multivic/Conversion/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
// --- Helper: Get or Insert External C Function ---
LLVM::LLVMFuncOp getOrInsertFunc(Operation *op, StringRef name, Type resultType, ArrayRef<Type> argTypes,
                                 PatternRewriter &rewriter)
{
    auto module = op->getParentOfType<ModuleOp>();
    auto func = module.lookupSymbol<LLVM::LLVMFuncOp>(name);
    if (func)
        return func;

    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(module.getBody());
    return rewriter.create<LLVM::LLVMFuncOp>(op->getLoc(), name, LLVM::LLVMFunctionType::get(resultType, argTypes));
}

// Conversion pattern for MultiVic AllocSPMOp to LLVM dialect
struct AllocSPMOpLowering : public ConvertOpToLLVMPattern<multivic::AllocSPMOp>
{
    using ConvertOpToLLVMPattern<multivic::AllocSPMOp>::ConvertOpToLLVMPattern;

    LogicalResult matchAndRewrite(multivic::AllocSPMOp op, OpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override
    {
        Location loc = op.getLoc();
        MemRefType memRefType = op.getMemref().getType();

        if (!memRefType.hasStaticShape())
        {
            return op.emitError("multivic.alloc_spm lowering only supports static shapes");
        }

        // Obtain raw pointer: either from a static address or a runtime allocation call
        Value rawPtr;
        Type voidPtrType = LLVM::LLVMPointerType::get(getContext());
        Type indexType = typeConverter->convertType(rewriter.getIndexType());

        if (auto staticAddrAttr = op->getAttrOfType<IntegerAttr>("static_address"))
        {
            // Static allocation: use inttoptr with the precomputed address
            Value addrConst = rewriter.create<LLVM::ConstantOp>(
                loc, indexType, rewriter.getIntegerAttr(indexType, staticAddrAttr.getInt()));
            rawPtr = rewriter.create<LLVM::IntToPtrOp>(loc, voidPtrType, addrConst);
        }
        else
        {
            // Dynamic allocation: call runtime alloc_spm function
            int64_t numElements = memRefType.getNumElements();
            unsigned elementByteWidth = memRefType.getElementType().getIntOrFloatBitWidth() / 8;
            int64_t totalSizeInBytes = numElements * elementByteWidth;

            Value sizeValue =
                rewriter.create<LLVM::ConstantOp>(loc, indexType, rewriter.getIntegerAttr(indexType, totalSizeInBytes));

            Type int16Type = IntegerType::get(getContext(), 16);
            LLVM::ConstantOp coreId =
                rewriter.create<LLVM::ConstantOp>(loc, int16Type, op->getAttrOfType<IntegerAttr>("worker_core_id"));
            LLVM::LLVMFuncOp allocFunc =
                getOrInsertFunc(op, "alloc_spm", voidPtrType, {indexType, int16Type}, rewriter);
            rawPtr = rewriter.create<LLVM::CallOp>(loc, allocFunc, ValueRange{sizeValue, coreId}).getResult();
        }

        // Address Space cast (ptr -> ptr)
        unsigned memSpace = 0;
        if (auto attr = memRefType.getMemorySpace())
        {
            if (auto intAttr = dyn_cast<IntegerAttr>(attr))
            {
                memSpace = intAttr.getInt();
            }
        }

        Value castedPtr = rawPtr;
        if (memSpace != 0)
        {
            Type targetPtrType = LLVM::LLVMPointerType::get(getContext(), memSpace);
            castedPtr = rewriter.create<LLVM::AddrSpaceCastOp>(loc, targetPtrType, rawPtr);
        }

        // Construct LLVM MemRef Descriptor
        Type llvmDescType = typeConverter->convertType(memRefType);
        if (!llvmDescType)
            return failure();

        MemRefDescriptor descriptor = MemRefDescriptor::poison(rewriter, loc, llvmDescType);
        descriptor.setAllocatedPtr(rewriter, loc, castedPtr);
        descriptor.setAlignedPtr(rewriter, loc, castedPtr);
        descriptor.setConstantOffset(rewriter, loc, 0);

        // Set sizes and strides
        int64_t stride = 1;
        for (int i = memRefType.getRank() - 1; i >= 0; --i)
        {
            descriptor.setConstantSize(rewriter, loc, i, memRefType.getDimSize(i));
            descriptor.setConstantStride(rewriter, loc, i, stride);
            stride *= memRefType.getDimSize(i);
        }

        rewriter.replaceOp(op, {descriptor});

        return success();
    }
};

struct DeallocSPMOpLowering : public ConvertOpToLLVMPattern<multivic::DeallocSPMOp>
{
    using ConvertOpToLLVMPattern<multivic::DeallocSPMOp>::ConvertOpToLLVMPattern;

    LogicalResult matchAndRewrite(multivic::DeallocSPMOp op, OpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override
    {
        Location loc = op.getLoc();
        Value memrefStruct = adaptor.getMemref();

        // Extract the allocated pointer
        MemRefDescriptor descriptor(memrefStruct);
        Value allocatedPtr = descriptor.allocatedPtr(rewriter, loc);

        // Prepare function signature for "void free_spm(void *ptr)"
        Type voidType = LLVM::LLVMVoidType::get(getContext());
        Type voidPtrType = LLVM::LLVMPointerType::get(getContext()); // Memory space 0
        Type int16Type = IntegerType::get(getContext(), 16);

        Value rawPtr = allocatedPtr;
        if (allocatedPtr.getType() != voidPtrType)
        {
            // Cast to void pointer if necessary
            rawPtr = rewriter.create<LLVM::AddrSpaceCastOp>(loc, voidPtrType, allocatedPtr);
        }

        // Insert or get the function symbol
        LLVM::LLVMFuncOp freeFunc = getOrInsertFunc(op, "free_spm", voidType, {voidPtrType, int16Type}, rewriter);

        LLVM::ConstantOp coreId =
            rewriter.create<LLVM::ConstantOp>(loc, int16Type, op->getAttrOfType<IntegerAttr>("worker_core_id"));
        // Call the function
        rewriter.create<LLVM::CallOp>(loc, freeFunc, ValueRange{rawPtr, coreId});
        // Erase the original operation
        rewriter.eraseOp(op);

        return success();
    }
};

struct WaitWorkerOpLowering : public ConvertOpToLLVMPattern<multivic::WaitWorkerOp>
{
    using ConvertOpToLLVMPattern<multivic::WaitWorkerOp>::ConvertOpToLLVMPattern;

    LogicalResult matchAndRewrite(multivic::WaitWorkerOp op, OpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const override
    {
        Location loc = op.getLoc();

        // Prepare function signature for "void wait_worker(int16_t core_id)"
        Type voidType = LLVM::LLVMVoidType::get(getContext());
        Type int16Type = IntegerType::get(getContext(), 16);

        // Insert or get the function symbol
        LLVM::LLVMFuncOp waitFunc = getOrInsertFunc(op, "wait_for_kernel_completion", voidType, {int16Type}, rewriter);

        LLVM::ConstantOp coreId =
            rewriter.create<LLVM::ConstantOp>(loc, int16Type, op->getAttrOfType<IntegerAttr>("worker_core_id"));
        // Call the function
        rewriter.create<LLVM::CallOp>(loc, waitFunc, ValueRange{coreId});
        // Erase the original operation
        rewriter.eraseOp(op);

        return success();
    }
};

struct ConvertMultiVicToLLVMPass : public multivic::impl::ConvertMultiVicToLLVMBase<ConvertMultiVicToLLVMPass>
{
    using Base = multivic::impl::ConvertMultiVicToLLVMBase<ConvertMultiVicToLLVMPass>;
    using Base::Base;

    void runOnOperation() override
    {
        ModuleOp module = getOperation();

        // Define Conversion Target
        LLVMConversionTarget target(getContext());
        target.addLegalDialect<LLVM::LLVMDialect>();
        target.addIllegalOp<multivic::AllocSPMOp, multivic::DeallocSPMOp, multivic::WaitWorkerOp>();

        // Configure lowering options, honoring the pass option for index bitwidth
        LowerToLLVMOptions options(&getContext());
        if (this->indexBitwidth != 0)
            options.overrideIndexBitwidth(this->indexBitwidth);
        LLVMTypeConverter typeConverter(&getContext(), options);

        // Populate rewrite patterns
        RewritePatternSet patterns(&getContext());
        patterns.add<AllocSPMOpLowering, DeallocSPMOpLowering, WaitWorkerOpLowering>(typeConverter);

        if (failed(applyPartialConversion(module, target, std::move(patterns))))
        {
            signalPassFailure();
        }
    }
};
} // anonymous namespace

namespace mlir::multivic
{
std::unique_ptr<Pass> createConvertMultiVicToLLVMPass()
{
    return std::make_unique<ConvertMultiVicToLLVMPass>();
}
} // namespace mlir::multivic
