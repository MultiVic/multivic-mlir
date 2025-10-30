#include <memory>
#include <vector>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/InitAllDialects.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassInstrumentation.h"
#include "mlir/Pass/PassManager.h"
#include "stablehlo/conversions/linalg/transforms/Passes.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

static llvm::cl::opt<std::string> inputFilename(llvm::cl::Positional, llvm::cl::desc("<input mlir file>"),
                                                llvm::cl::Required);

// TODO make optional, remove default value, otherwise multithreading is always disabled and debug output is always
// generated
static llvm::cl::opt<std::string> intermediateIRDir(
    "intermediate-ir-dir",
    llvm::cl::desc(
        "Directory to save the intermediate IR files. IMPORTANT: If set compiler passes are not multithreaded"),
    llvm::cl::init("./data/intermediate-results/"));

struct MVMLinalgTilePass : public mlir::PassWrapper<MVMLinalgTilePass, mlir::OperationPass<mlir::func::FuncOp>>
{
    MVMLinalgTilePass(const std::vector<int64_t> &tileSizes) : tileSizes(tileSizes)
    {
    }

    mlir::StringRef getArgument() const override
    {
        return "mvm-linalg-tile";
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

    // TODO register only necessary dialects, to reduce binary size, currently not clear which ones are necessary
    mlir::registerAllDialects(registry);
    mlir::stablehlo::registerAllDialects(registry);
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();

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

    // Enable IR printing if intermediateIRDir is set, disable multithreading to do so
    if (intermediateIRDir.getValue() != "")
    {
        context.disableMultithreading();
        pm.enableIRPrintingToFileTree(
            nullptr, [](mlir::Pass *pass, mlir::Operation *op) { return true; }, true, true, false,
            intermediateIRDir.getValue());
    }

    // Add the stablehlo-legalize-to-linalg pass
    funcPM.addPass(mlir::stablehlo::createStablehloLegalizeToLinalgPass());

    // Add the linalg-tile pass with example tile sizes
    // TODO Tile size is completely random here, should depend on heuristic and system parameters
    std::vector<int64_t> tileSizes = {8, 8};
    funcPM.addPass(std::make_unique<MVMLinalgTilePass>(tileSizes));

    // Apply the pass
    if (mlir::failed(pm.run(*module)))
    {
        llvm::errs() << "Failed to apply Passes\n";
        return 1;
    }

    llvm::outs() << "Successfully applied Passes\n";

    return 0;
}
