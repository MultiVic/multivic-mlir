#ifndef MULTIVIC_CONVERSION_PASSES_TD_
#define MULTIVIC_CONVERSION_PASSES_TD_

include "mlir/Pass/PassBase.td"

def ConvertMultiVicToLLVM : Pass<"convert-multivic-to-llvm", "ModuleOp"> {
  let summary = "Lower MultiVic custom ops to LLVM calls.";
  let description = [{
    Lowers 'multivic.alloc_spm' and 'multivic.dealloc_spm' to function calls 
    to the MultiVic runtime library. 
    It also constructs the necessary LLVM MemRef descriptors.
  }];
  
  // Defines the C++ constructor name we will implement
  let constructor = "mlir::multivic::createConvertMultiVicToLLVMPass()";
  
  // Declares that we depend on the LLVM dialect
  let dependentDialects = ["mlir::LLVM::LLVMDialect", "mlir::memref::MemRefDialect", "mlir::multivic::MultiVicDialect"];

  let options = [
    Option<"indexBitwidth", "index-bitwidth", "unsigned", "64",
           "Bitwidth for lowering index type to integer in LLVM">
  ];
}

#endif // MULTIVIC_CONVERSION_PASSES_TD_
