#ifndef MULTIVIC_DIALECT_TD
#define MULTIVIC_DIALECT_TD

include "mlir/IR/DialectBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

// --- 1. Dialect Definition ---
def MultiVic_Dialect : Dialect {
  let name = "multivic";
  let cppNamespace = "::mlir::multivic";
  let summary = "Dialect for Multi-Vector-Core architecture";
  
  // We will define operations and attributes, so we need these enabled
  let useDefaultAttributePrinterParser = 1;
}

// --- 2. Enum Attribute: Target ---
// This replaces the "worker_core" string
def Target_Management : I32EnumAttrCase<"ManagementCore", 0, "management_core">;
def Target_Worker     : I32EnumAttrCase<"WorkerCore", 1, "worker_core">;

def TargetEnum : I32EnumAttr<"Target", "Target core for execution",
                             [Target_Management, Target_Worker]> {
  let cppNamespace = "::mlir::multivic";
  let genSpecializedAttr = 0;
}

def TargetAttr : EnumAttr<MultiVic_Dialect, TargetEnum, "target"> {
  let assemblyFormat = "`<` $value `>`";
}

// --- 3. Operations ---

// Base class for MultiVic operations
class MultiVic_Op<string mnemonic, list<Trait> traits = []> :
    Op<MultiVic_Dialect, mnemonic, traits>;

// Operation: alloc_spm
// Allocates memory in the Scratchpad.
def AllocSPMOp : MultiVic_Op<"alloc_spm", [MemoryEffects<[MemAlloc]>]> {
  let summary = "Allocates a buffer in Scratchpad Memory";
  
  // Arguments: dynamic sizes (for dynamic shapes) and optional alignment
  let arguments = (ins Variadic<Index>:$dynamicSizes, I64Attr:$worker_core_id, OptionalAttr<I64Attr>:$alignment);
  
  // Result: The allocated memref
  let results = (outs AnyMemRef:$memref);

  // Custom assembly format for cleaner IR
  let assemblyFormat = "`(` $dynamicSizes `)` attr-dict `:` type($memref)";
}

// Operation: dealloc_spm
// Frees memory in the Scratchpad.
def DeallocSPMOp : MultiVic_Op<"dealloc_spm", [MemoryEffects<[MemFree]>]> {
  let summary = "Deallocates a buffer from Scratchpad Memory";
  
  let arguments = (ins AnyMemRef:$memref, I64Attr:$worker_core_id);
  
  let assemblyFormat = "$memref attr-dict `:` type($memref)";
}

def WaitWorkerOp : MultiVic_Op<"wait_worker"> {
  let summary = "Waits for a worker core to complete its task";
  
  let arguments = (ins I64Attr:$worker_core_id);
  
  let assemblyFormat = "attr-dict";
}

#endif // MULTIVIC_DIALECT_TD
