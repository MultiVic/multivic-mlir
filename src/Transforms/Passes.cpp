#include "multivic/Passes.h" // TODO get rid of this completely and tiling pass implemented here in a later refactoring
#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

#define GEN_PASS_REGISTRATION
#include "multivic/Transforms/Passes.h.inc"

namespace
{
// --- Pass Implementations ---

/*
MultivicLinalgTilePass tiles Linalg operations. The tile sizes are provided as a parameter (std::vector<int64_t>).
Very basic naive implementation for testing purposes.
*/
struct MultivicLinalgTilePass
    : public mlir::PassWrapper<MultivicLinalgTilePass, mlir::OperationPass<mlir::func::FuncOp>>
{
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MultivicLinalgTilePass)

    // (Implementation is the same as before)
    MultivicLinalgTilePass(const std::vector<int64_t> &tileSizes) : tileSizes(tileSizes)
    {
    }
    mlir::StringRef getArgument() const override
    {
        return "multivic-linalg-tile";
    }
    mlir::StringRef getName() const override
    {
        return "Multivic Linalg Tile Pass";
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

namespace mlir::multivic
{

std::unique_ptr<mlir::Pass> createMultivicLinalgTilePass(const std::vector<int64_t> &tileSizes)
{
    return std::make_unique<MultivicLinalgTilePass>(tileSizes);
}

void registerMultivicPasses()
{
    registerPasses();
}

} // namespace mlir::multivic
