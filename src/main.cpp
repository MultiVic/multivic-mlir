#include <memory>
#include <vector>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "stablehlo/conversions/linalg/transforms/Passes.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

static llvm::cl::opt<std::string> inputFilename(llvm::cl::Positional, llvm::cl::desc("<input mlir file>"),
                                                llvm::cl::Required);

struct MVMLinalgTilePass : public mlir::PassWrapper<MVMLinalgTilePass, mlir::OperationPass<mlir::func::FuncOp>>
{
    MVMLinalgTilePass(const std::vector<int64_t> &tileSizes) : tileSizes(tileSizes)
    {
    }

    void runOnOperation() override
    {
        // Get the operation this pass is running on
        auto funcOp = getOperation();

        // Collect all linalg ops
        std::vector<mlir::linalg::LinalgOp> linalgOps;
        funcOp.walk([&](mlir::linalg::LinalgOp op) { linalgOps.push_back(op); });

        mlir::PatternRewriter rewriter(funcOp.getContext());

        // Setup tiling options
        mlir::linalg::LinalgTilingOptions options;
        options.setTileSizes(tileSizes);

        for (mlir::linalg::LinalgOp op : linalgOps)
        {
            auto tiledOp = mlir::linalg::tileLinalgOp(rewriter, op, options);
            if (failed(tiledOp))
            {
                op.emitError("Tiling failed");
                signalPassFailure();
                return;
            }

            rewriter.replaceOp(op, tiledOp->loops.front()->getResults());
        }
    }

  private:
    std::vector<int64_t> tileSizes;
};

int main(int argc, char **argv)
{
    llvm::cl::ParseCommandLineOptions(argc, argv, "StableHLO to Linalg converter\n");

    // Set up the MLIR context and register the necessary dialects
    mlir::MLIRContext context;
    mlir::DialectRegistry registry;
    context.loadDialect<mlir::func::FuncDialect>();
    context.loadDialect<mlir::linalg::LinalgDialect>();
    mlir::stablehlo::registerAllDialects(registry);
    context.appendDialectRegistry(registry);

    // Parse the input file
    mlir::OwningOpRef<mlir::ModuleOp> module = mlir::parseSourceFile<mlir::ModuleOp>(inputFilename, &context);

    if (!module)
    {
        llvm::errs() << "Failed to load file: " << inputFilename << "\n";
        return 1;
    }

    // Create a pass manager
    mlir::PassManager pm(&context);

    mlir::OpPassManager &funcPM = pm.nest<mlir::func::FuncOp>();

    // Add the stablehlo-legalize-to-linalg pass
    funcPM.addPass(mlir::stablehlo::createStablehloLegalizeToLinalgPass());

    // Add the linalg-tile pass with example tile sizes
    std::vector<int64_t> tileSizes = {8, 8}; // Example tile sizes
    funcPM.addPass(std::make_unique<MVMLinalgTilePass>(tileSizes));

    // Apply the pass
    if (mlir::failed(pm.run(*module)))
    {
        llvm::errs() << "Failed to apply stablehlo-legalize-to-linalg pass\n";
        return 1;
    }

    // Output the transformed module
    module->print(llvm::outs());

    return 0;
}
