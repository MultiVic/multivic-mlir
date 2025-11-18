#ifndef MVM_TRANSFORM_PASSES_TD
#define MVM_TRANSFORM_PASSES_TD

include "mlir/Pass/PassBase.td"

def MarkWorkerCoreComputations : Pass<"mark-worker-core-computations", "func::FuncOp"> {
  let summary = "Mark Linalg ops for worker core execution.";
  let constructor = "mlir::mvm::createMarkWorkerCoreComputationsPass()";
}

#endif // MVM_TRANSFORM_PASSES_TD
