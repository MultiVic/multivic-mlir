#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/transforms/Passes.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

static llvm::cl::opt<std::string> inputFilename(llvm::cl::Positional, llvm::cl::desc("<input mlir file>"),
                                                llvm::cl::Required);

int main(int argc, char **argv)
{
    llvm::cl::ParseCommandLineOptions(argc, argv, "StableHLO to Linalg converter\n");

    // Set up the MLIR context and register the necessary dialects
    mlir::MLIRContext context;
    context.loadDialect<mlir::func::FuncDialect>();
    context.loadDialect<mlir::linalg::LinalgDialect>();
    stablehlo::registerAllDialects(context);

    // Parse the input file
    mlir::OwningOpRef<mlir::ModuleOp> module = mlir::parseSourceFile<mlir::ModuleOp>(inputFilename, &context);

    if (!module)
    {
        llvm::errs() << "Failed to load file: " << inputFilename << "\n";
        return 1;
    }

    // Create a pass manager
    mlir::PassManager pm(&context);

    // Add the stablehlo-legalize-to-linalg pass
    pm.addNestedPass<mlir::func::FuncOp>(stablehlo::createLegalizeStablehloToLinalgPass());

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