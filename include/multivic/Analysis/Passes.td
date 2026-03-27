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

def ExportSchedulePass : Pass<"export-schedule", "::mlir::ModuleOp"> {
  let summary = "Export the schedule of operation blocks for multivic to a JSON file, for WCET analysis.";
  let description = [{
    Exports the schedule of operation blocks for multivic to a JSON file, for WCET analysis. The pass traverses the operation blocks in the module and generates a JSON representation of their schedule, which can be used for Worst-Case Execution Time (WCET) analysis.
    Kernel launches and wait for kernel completion are the borders of blocks.
  }];

  let constructor = "::mlir::multivic::createExportSchedulePass()";
  let options = [
    Option<"outputFile", "output-file", "std::string", "\"schedule.json\"", "Output file for the exported schedule in JSON format.">,
  ];
}

#endif // MULTIVIC_ANALYSIS_PASSES_TD
