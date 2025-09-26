#include "stablehlo/dialect/StablehloOps.h"
#include "mlir/IR/MLIRContext.h"
#include "llvm/Support/raw_ostream.h"

int main() {
    mlir::MLIRContext context;
    context.loadDialect<mlir::stablehlo::StablehloDialect>();
    llvm::outs() << "StableHLO dialect loaded successfully!\n";
    return 0;
}