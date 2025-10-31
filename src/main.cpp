#include <memory>
#include <vector>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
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

// --- HEADERS FOR THE FINAL LOWERING PASS ---
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Target/LLVMIR/TypeToLLVM.h"
#include "mlir/Transforms/DialectConversion.h"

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

struct FinalLoweringPassToLLVM : public mlir::PassWrapper<FinalLoweringPassToLLVM, mlir::OperationPass<mlir::ModuleOp>>
{
    void getDependentDialects(mlir::DialectRegistry &registry) const override
    {
        registry.insert<mlir::LLVM::LLVMDialect>();
    }

    mlir::StringRef getArgument() const override
    {
        return "final-lowering-pass-to-llvm";
    }

    void runOnOperation() override
    {
        // Conversion target
        mlir::LLVMConversionTarget target(getContext());
        target.addLegalOp<mlir::ModuleOp>();

        // Allow to create temporary UnrealizedConversionCastOp during conversion
        target.addLegalOp<mlir::UnrealizedConversionCastOp>();

        // Type converter
        mlir::LLVMTypeConverter typeConverter(&getContext());

        // Rewrite patterns
        mlir::RewritePatternSet patterns(&getContext());
        mlir::arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);
        mlir::populateFinalizeMemRefToLLVMConversionPatterns(typeConverter, patterns);
        mlir::cf::populateControlFlowToLLVMConversionPatterns(typeConverter, patterns);
        mlir::populateFuncToLLVMConversionPatterns(typeConverter, patterns);

        // Apply full conversion
        if (failed(mlir::applyFullConversion(getOperation(), target, std::move(patterns))))
        {
            signalPassFailure();
        }
    }
};

int main(int argc, char **argv)
{
    mlir::registerPassManagerCLOptions();
    llvm::cl::ParseCommandLineOptions(argc, argv, "StableHLO to Linalg converter\n");

    // Set up the MLIR context and register the necessary dialects
    mlir::MLIRContext context;
    mlir::DialectRegistry registry;

    // TODO register only necessary dialects, to reduce binary size, currently not clear which ones are
    // necessary
    mlir::registerAllDialects(registry);
    mlir::stablehlo::registerAllDialects(registry);

    mlir::stablehlo::registerStablehloLinalgTransformsPasses();
    mlir::registerAllPasses();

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
    // mlir::OpPassManager &funcPM = pm.nest<mlir::func::FuncOp>();

    if (mlir::failed(mlir::applyPassManagerCLOptions(pm)))
    {
        llvm::errs() << "Failed to apply pass manager CL options\n";
        return 1;
    }

    // Enable IR printing if intermediateIRDir is set, disable multithreading to do so
    if (intermediateIRDir.getValue() != "")
    {
        context.disableMultithreading();
        pm.enableIRPrintingToFileTree(
            nullptr, [](mlir::Pass *pass, mlir::Operation *op) { return true; }, true, true, false,
            intermediateIRDir.getValue());
    }

    // Define pipeline passes with strings (mlir-opt Syntax)
    std::string pipeline = "func.func(stablehlo-legalize-to-linalg),"
                           "one-shot-bufferize{bufferize-function-boundaries},"
                           "func.func(convert-linalg-to-loops,convert-scf-to-cf)";

    // Use the pipeline parser to build the pass manager.
    if (mlir::failed(mlir::parsePassPipeline(pipeline, pm)))
    {
        llvm::errs() << "Failed to parse pass pipeline: " << pipeline << "\n";
        return 1;
    }

    pm.addPass(std::make_unique<FinalLoweringPassToLLVM>());
    pm.addPass(mlir::createReconcileUnrealizedCastsPass());

    // Add the stablehlo-legalize-to-linalg pass
    // funcPM.addPass(mlir::stablehlo::createStablehloLegalizeToLinalgPass());

    // TODO Tiling commented out, optimizations will be added later
    // TODO Tile size is completely random here, should depend on heuristic and system parameters
    // std::vector<int64_t> tileSizes = {8, 8};
    // funcPM.addPass(std::make_unique<MVMLinalgTilePass>(tileSizes));

    // Apply the pass
    if (mlir::failed(pm.run(*module)))
    {
        llvm::errs() << "Failed to apply Passes\n";
        return 1;
    }

    llvm::outs() << "Successfully applied Passes\n";

    return 0;
}
