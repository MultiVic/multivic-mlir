#ifndef MULTIVIC_ANALYSIS_PASSES_TD
#define MULTIVIC_ANALYSIS_PASSES_TD

include "mlir/Pass/PassBase.td"

def InferKernelAccessAttributesPass : Pass<"infer-kernel-access-attributes", "::mlir::ModuleOp"> {
  let summary = "Infer access attributes for kernel functions.";
  let description = [{
    Infers access attributes (read, write, read-write) for kernel functions
    based on their memory access patterns. Sets argument attributes multivic.access accordingly.
  }];

  let constructor = "::mlir::multivic::createInferKernelAccessAttributesPass()";
}


#endif // MULTIVIC_ANALYSIS_PASSES_TD
