#ifndef MULTIVIC_PASSES_TD
#define MULTIVIC_PASSES_TD

include "mlir/Pass/PassBase.td"

def InsertExplicitDataMovements : Pass<"insert-explicit-data-movements", "func::FuncOp"> {
  let summary = "Insert allocs and copies for data movement.";
  let description = [{
    Explicitly manages data movement between DRAM and Worker Core Scratchpads.
  }];
  
  // This tells TableGen what C++ function to call to create the pass
  let constructor = "multivic::createInsertExplicitDataMovementsPass()";
  
  // We need to rely on our dialect
  let dependentDialects = ["multivic::MultiVicDialect", "memref::MemRefDialect"];
}

#endif // MULTIVIC_PASSES_TD
