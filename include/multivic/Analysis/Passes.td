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

def ClusterWorkerOpsPass : Pass<"cluster-worker-ops", "::mlir::ModuleOp"> {
  let summary = "Cluster worker operations to be executed together in one kernel.";
  let description = [{
    Analyzes the module to identify and cluster worker operations that can be
    executed together within a single kernel function. Annotates a cluster_id attribute for the 
    outlining pass.
  }];
  let constructor = "::mlir::multivic::createClusterWorkerOpsPass()";
}



#endif // MULTIVIC_ANALYSIS_PASSES_TD
