// src/Passes.cpp
#include "multivic/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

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

} // namespace

// --- Factory Functions and Registration ---

namespace mlir::mvm
{

std::unique_ptr<mlir::Pass> createMVMLinalgTilePass(const std::vector<int64_t> &tileSizes)
{
    return std::make_unique<MVMLinalgTilePass>(tileSizes);
}

} // namespace mlir::mvm
