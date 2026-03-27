#ifndef MULTIVIC_TRANSFORMS_PASSES_TD
#define MULTIVIC_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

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

def AssignKernelIDs : Pass<"assign-kernel-ids", "::mlir::ModuleOp"> {
  let summary = "Assign unique kernel IDs to worker core functions.";
  let description = [{
    Assigns unique kernel IDs to functions intended to run on the worker core.
    The ids will be used to launch the kernels from the management core.
  }];

  let constructor = "::mlir::multivic::createAssignKernelIDsPass()";
  let dependentDialects = ["::mlir::func::FuncDialect"];
}

def GenerateKernelWrappers : Pass<"generate-kernel-wrappers", "::mlir::ModuleOp"> {
  let summary = "Generate kernel wrapper functions for worker core functions.";
  let description = [{
    Generates wrapper functions for each worker core function. Adds a kernel table and does the 
    unpacking of arguments from a flat buffer to the kernel function signature.
  }];

  let constructor = "::mlir::multivic::createGenerateKernelWrappersPass()";
  let dependentDialects = ["::mlir::LLVM::LLVMDialect"];
  
  let options = [
    Option<"indexBitwidth", "index-bitwidth", "unsigned", "64", "Bitwidth for lowering index type (pointer arithmetic)">
    ];
}

def LowerWorkerCallsToLaunchCommands : Pass<"lower-worker-calls-to-launch-commands", "::mlir::ModuleOp"> {
  let summary = "Lower worker core function calls to launch commands.";
  let description = [{
    Lowers calls to worker core functions into calls of launch_kernel. Passes the kernel ID and packs a flat
    buffer of arguments.
  }];

  let constructor = "::mlir::multivic::createLowerWorkerCallsToLaunchCommandsPass()";
  let dependentDialects = ["::mlir::LLVM::LLVMDialect"];

  let options = [
    Option<"indexBitwidth", "index-bitwidth", "unsigned", "64", "Bitwidth for lowering index type (pointer arithmetic)">,
    ListOption<"dSPMLocalAddresses", "dspm-local-addresses", "unsigned", "Local addresses of the worker core D-SPMs to be used for address remapping during lowering.">,
    ListOption<"dSPMGlobalAddresses", "dspm-global-addresses", "unsigned", "Global addresses of the worker core D-SPMs to be used for address remapping during lowering.">,
    ];
}

def InsertGem5ProfilingHooks : Pass<"insert-gem5-profiling-hooks", "::mlir::ModuleOp"> {
  let summary = "Insert gem5 profiling hooks to dump gem5 statistics.";
  let description = [{
    Inserts gem5 profiling hooks, e.g. around kernel launches, to dump gem5 statistics at those points.
  }];

  let constructor = "::mlir::multivic::createInsertGem5ProfilingHooksPass()";
  let dependentDialects = ["::mlir::LLVM::LLVMDialect"];
}

def TileAndFuseLinalg : Pass<"tile-and-fuse-linalg", "::mlir::func::FuncOp"> {
  let summary = "Tile and greedy fuse linalg ops and assign core ids to tiles.";
  let description = [{
    Tiles and greedily fuses linalg operations, then assigns core IDs to the tiles for distribution across multiple cores.
  }];
  let constructor = "::mlir::multivic::createTileAndFuseLinalgPass()";
  let dependentDialects = ["::mlir::linalg::LinalgDialect"];

  let options = [
    Option<"spmSize", "spm-size", "unsigned", "65536", "Size of the data scratchpad memory for tiling decisions">,
    Option<"reservedSlack", "reserved-slack", "unsigned", "4096", "Reserved slack in the scratchpad memory to account for non-tiled data and control flow overhead">,
    Option<"numCores", "num-cores", "unsigned", "2", "Number of worker cores to distribute computations to, used for core ID assignment">
  ];
}

def BubbleUpKernelCalls : Pass<"bubble-up-kernel-calls", "::mlir::func::FuncOp"> {
  let summary = "Bubble up kernel calls with allocation, address calculation and copy-in";
  let description = [{
    Bubbles up kernel calls along with their associated allocation, address calculation, and copy-in operations to the highest possible scope within the function.
    Allows for parallel execution of kernels by ensuring that all necessary setup operations are performed before the kernel calls.
  }];

  let constructor = "::mlir::multivic::createBubbleUpKernelCallsPass()";
}

def DecomposeStridedCopies : Pass<"decompose-strided-copies", "::mlir::func::FuncOp"> {
  let summary = "Decompose strided memref copies into loops over non-dense dimensions";
  let description = [{
    Decomposes memref.copy operations with non-dense (strided) memory layouts into nested loops
    over the non-dense outer dimensions, with 2D-DMA-compatible copies for the inner contiguous dimensions.
    This enables hardware 2D DMA to be used efficiently for multi-dimensional tensor copies where
    outer dimensions (e.g., channels) are not contiguously laid out in memory.
    
    For example, a 4D copy [1, 16, 16, 16] with strides [200704, 12544, 112, 1] where channels
    are non-dense will be decomposed into a loop over channels, with each iteration performing
    a 2D strided copy that can use hardware 2D DMA.
  }];

  let constructor = "::mlir::multivic::createDecomposeStridedCopiesPass()";
  let dependentDialects = ["::mlir::memref::MemRefDialect", "::mlir::scf::SCFDialect", "::mlir::arith::ArithDialect"];
}

def LinearizeAndUnrollLoops : Pass<"linearize-and-unroll-loops", "::mlir::ModuleOp"> {
  let summary = "Linearize multi-dimensional loops and unroll them by the number of worker cores.";
  let description = [{
    Linearizes multi-dimensional loops into single-dimensional loops and unrolls them
    by the specified number of worker cores to enable parallel execution across cores.
  }];  

  let constructor = "::mlir::multivic::createLinearizeAndUnrollLoopsPass()";
  let options = [
          Option<"numCores", "num-cores", "unsigned", "2", "Number of cores to distribute computations to">,
  ];
}

def CustomBufferization : Pass<"custom-bufferization", "::mlir::ModuleOp"> {
  let summary = "Apply custom bufferization strategies for multivic.";
  let description = [{
    Applies custom bufferization strategies tailored for the multivic architecture,
    optimizing memory usage and data movement between different memory hierarchies.
  }];

  let constructor = "::mlir::multivic::createCustomBufferizationPass()";
}

def SPMBufferReuse : Pass<"spm-buffer-reuse", "::mlir::func::FuncOp"> {
  let summary = "Reuse scratchpad memory buffers, saves alloc operations and copy operations for constants.";
  let description = [{
    Reuses scratchpad memory buffers to minimize the number of allocation operations
    and copy operations for constant data, improving memory efficiency and performance.
  }];

  let constructor = "::mlir::multivic::createSPMBufferReusePass()";
}

def StaticSPMAllocation : Pass<"static-spm-allocation", "::mlir::ModuleOp"> {
  let summary = "Assign static addresses to scratchpad memory allocations.";
  let description = [{
    Analyzes buffer liveness and assigns static addresses to scratchpad memory
    allocations, replacing dynamic runtime allocation with compile-time computed
    addresses. Uses a first-fit liveness-based allocator that reuses freed memory
    regions when buffer lifetimes do not overlap.

    Each alloc_spm operation is annotated with a `static_address` attribute
    containing the computed global address. All corresponding dealloc_spm
    operations are erased since memory management becomes fully static.

    The subsequent convert-multivic-to-llvm pass recognizes the `static_address`
    attribute and emits an inttoptr instead of a runtime allocation call.
  }];

  let constructor = "::mlir::multivic::createStaticSPMAllocationPass()";

  let options = [
    ListOption<"dSpmGlobalAddresses", "dspm-global-addresses", "unsigned",
               "Global addresses of the worker core D-SPMs">,
    ListOption<"dSpmSizes", "dspm-sizes", "unsigned",
               "Sizes of the worker core D-SPMs in bytes">,
    ListOption<"stackSizes", "stack-sizes", "unsigned",
               "Stack sizes reserved in each worker core D-SPM">,
    ListOption<"heapOffsets", "heap-offsets", "unsigned",
               "Heap start offsets within each worker core D-SPM (bytes from D-SPM base)">
  ];
}

def SkipBufferInitializations : Pass<"skip-buffer-initializations", "::mlir::func::FuncOp"> {
  let summary = "Remove buffer initialization operations for debugging.";
  let description = [{
    Removes linalg.fill and linalg.map operations that initialize buffers.
    This is a debugging pass to test if initialization loops are causing performance issues.
    WARNING: This will leave buffers uninitialized and produce incorrect results!
  }];

  let constructor = "::mlir::multivic::createSkipBufferInitializationsPass()";
  let dependentDialects = ["::mlir::linalg::LinalgDialect"];
}

#endif // MULTIVIC_TRANSFORMS_PASSES_TD
