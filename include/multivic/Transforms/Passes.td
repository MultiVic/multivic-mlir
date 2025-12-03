#ifndef MULTIVIC_TRANSFORMS_PASSES_TD
#define MULTIVIC_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def MarkWorkerCoreComputations : Pass<"mark-worker-core-computations", "::mlir::func::FuncOp"> {
  let summary = "Mark Linalg ops that should run on the worker core.";
  let description = [{
    Marks Linalg operations that are to be executed on the Worker Core.
  }];

  let constructor = "::mlir::multivic::createMarkWorkerCoreComputationsPass()";

  let dependentDialects = ["::mlir::linalg::LinalgDialect"];
}

def OutlineWorkerCoreComputations : Pass<"outline-worker-core-computations", "::mlir::ModuleOp"> {
  let summary = "Outline worker core computations into separate functions.";
  let description = [{
    Outlines computations marked for the Worker Core into separate functions.
  }];

  let constructor = "::mlir::multivic::createOutlineWorkerCoreComputationsPass()";

  let dependentDialects = ["::mlir::func::FuncDialect"];
}

def InsertExplicitDataMovements : Pass<"insert-explicit-data-movements", "::mlir::ModuleOp"> {
  let summary = "Insert allocs and copies for data movement.";
  let description = [{
    Explicitly manages data movement between DRAM and Worker Core Scratchpads.
  }];
  
  // This tells TableGen what C++ function to call to create the pass
  let constructor = "::mlir::multivic::createInsertExplicitDataMovementsPass()";
  
  // We need to rely on our dialect
  let dependentDialects = ["::mlir::memref::MemRefDialect"];
}

def SplitModule : Pass<"split-module", "::mlir::ModuleOp"> {
  let summary = "Split module into separate modules for host and worker cores.";
  let description = [{
    Splits the module into separate modules for host and worker cores.
  }];

  let constructor = "::mlir::multivic::createSplitModulePass()";

  let dependentDialects = ["::mlir::func::FuncDialect"];
}

#endif // MULTIVIC_TRANSFORMS_PASSES_TD
