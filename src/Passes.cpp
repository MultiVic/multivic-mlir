// src/Passes.cpp
#include "mvm/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

// Includes for the final lowering patterns
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"

namespace
{
// --- Pass Implementations ---

/*
MVMLinalgTilePass tiles Linalg operations. The tile sizes are provided as a parameter (std::vector<int64_t>).
Very basic naive implementation for testing purposes.
*/
struct MVMLinalgTilePass : public mlir::PassWrapper<MVMLinalgTilePass, mlir::OperationPass<mlir::func::FuncOp>>
{
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MVMLinalgTilePass)

    // (Implementation is the same as before)
    MVMLinalgTilePass(const std::vector<int64_t> &tileSizes) : tileSizes(tileSizes)
    {
    }
    mlir::StringRef getArgument() const override
    {
        return "mvm-linalg-tile";
    }
    mlir::StringRef getName() const override
    {
        return "MVM Linalg Tile Pass";
    }
    void runOnOperation() override
    {
        auto funcOp = getOperation();
        std::vector<mlir::linalg::LinalgOp> linalgOps;
        funcOp.walk([&](mlir::linalg::LinalgOp op) { linalgOps.push_back(op); });
        mlir::PatternRewriter rewriter(funcOp.getContext());
        mlir::linalg::LinalgTilingOptions options;
        options.setTileSizes(tileSizes);
        for (mlir::linalg::LinalgOp op : linalgOps)
        {
            auto tiledOp = mlir::linalg::tileLinalgOp(rewriter, op, options);
            if (failed(tiledOp))
            {
                signalPassFailure();
                return;
            }
            rewriter.replaceOp(op, tiledOp->loops.front()->getResults());
        }
    }

  private:
    std::vector<int64_t> tileSizes;
};

/*
FinalLoweringPassToLLVM lowers the entire given module to LLVM dialect.
It combines various conversion patterns for arith, func, memref, and control flow dialects, present in upstream MLIR.
*/
struct FinalLoweringPassToLLVM : public mlir::PassWrapper<FinalLoweringPassToLLVM, mlir::OperationPass<mlir::ModuleOp>>
{
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FinalLoweringPassToLLVM)

    // (Implementation is the same as before)
    void getDependentDialects(mlir::DialectRegistry &registry) const override
    {
        registry.insert<mlir::LLVM::LLVMDialect>();
    }
    mlir::StringRef getArgument() const override
    {
        return "final-lowering-pass-to-llvm";
    }
    mlir::StringRef getName() const override
    {
        return "Final Lowering to LLVM";
    }
    void runOnOperation() override
    {
        mlir::LLVMConversionTarget target(getContext());

        target.addLegalOp<mlir::ModuleOp>();
        target.addLegalOp<mlir::UnrealizedConversionCastOp>();

        mlir::LowerToLLVMOptions options(&getContext());
        // TODO probably applies to all functions, not only entry point
        options.useBarePtrCallConv = false;
        mlir::LLVMTypeConverter typeConverter(&getContext(), options);

        mlir::RewritePatternSet patterns(&getContext());
        mlir::arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);
        mlir::populateFinalizeMemRefToLLVMConversionPatterns(typeConverter, patterns);
        mlir::cf::populateControlFlowToLLVMConversionPatterns(typeConverter, patterns);
        mlir::populateFuncToLLVMConversionPatterns(typeConverter, patterns);

        if (failed(mlir::applyFullConversion(getOperation(), target, std::move(patterns))))
        {
            signalPassFailure();
        }
    }
};
} // namespace

// --- Factory Functions and Registration ---

namespace mlir::mvm
{

std::unique_ptr<mlir::Pass> createMVMLinalgTilePass(const std::vector<int64_t> &tileSizes)
{
    return std::make_unique<MVMLinalgTilePass>(tileSizes);
}

std::unique_ptr<mlir::Pass> createFinalLoweringPassToLLVM()
{
    return std::make_unique<FinalLoweringPassToLLVM>();
}

} // namespace mlir::mvm
