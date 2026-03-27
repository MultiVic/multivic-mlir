#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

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
        SmallVector<memref::CopyOp> copyOps;
        module.walk([&](memref::CopyOp copyOp) {
            auto srcType = dyn_cast<MemRefType>(copyOp.getSource().getType());
            auto dstType = dyn_cast<MemRefType>(copyOp.getTarget().getType());

            // We are looking for CopyOps that copy from/to SPM buffers. We look for copies where either the source or
            // the destination have memory space 1 (SPM memories)
            if ((srcType && srcType.getMemorySpaceAsInt() == 1) || (dstType && dstType.getMemorySpaceAsInt() == 1))
            {
                copyOps.push_back(copyOp);
            }
        });

        if (copyOps.empty())
            return; // No dma transfers found, do nothing

        // Declare writeStamp function with signature: void(uint16, uint32)
        auto voidType = LLVM::LLVMVoidType::get(context);
        auto i16Type = IntegerType::get(context, 16);
        auto i32Type = IntegerType::get(context, 32);

        auto writeStampFunctionType = LLVM::LLVMFunctionType::get(voidType, {i16Type, i32Type});

        declareFunctionIfNotExists(module, "writeStamp", writeStampFunctionType);

        // Insert profiling calls before and after each dma transfer which involves the SPM.
        for (auto op : copyOps)
        {
            auto shape = op.getSource().getType().getShape();
            auto elementBitWidth = op.getSource().getType().getElementType().getIntOrFloatBitWidth();
            uint32_t transferSizeBytes =
                std::accumulate(shape.begin(), shape.end(), 1UL, std::multiplies<size_t>()) * elementBitWidth / 8;

            // Create constant arguments 2 = dma_start, 3 = dma_end, transfer_size for the second argument
            builder.setInsertionPoint(op);
            auto dmaStartIdConst = builder.create<LLVM::ConstantOp>(op.getLoc(), i16Type, builder.getI16IntegerAttr(2));
            auto transferSizeConst =
                builder.create<LLVM::ConstantOp>(op.getLoc(), i32Type, builder.getI32IntegerAttr(transferSizeBytes));

            // Insert the write command before the dma transfer
            builder.create<LLVM::CallOp>(op.getLoc(), TypeRange{}, "writeStamp",
                                         ValueRange{dmaStartIdConst, transferSizeConst});

            // Insert the write command after the dma transfer
            builder.setInsertionPointAfter(op);
            auto dmaEndIdConst = builder.create<LLVM::ConstantOp>(op.getLoc(), i16Type, builder.getI16IntegerAttr(3));
            builder.create<LLVM::CallOp>(op.getLoc(), TypeRange{}, "writeStamp",
                                         ValueRange{dmaEndIdConst, transferSizeConst});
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
