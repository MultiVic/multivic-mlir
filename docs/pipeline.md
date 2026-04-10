# MLIR Compiler Pipeline
This document provides an overview of the MLIR compiler pipeline, detailing the various stages involved in transforming high-level representations into optimized machine code.

The compilation for the MultiVic hardware platform constist of multiple parts. The first part runs on the complete model, and split the model into kernels which are executed on the worker cores and code which is executed on the management core. The management core orchestrates the execution of the kernels on the worker cores, and handles data movement. After the model is split into a worker module and a management module, both modules are compiled with a dedicated pipeline.

Clean-Up passes like canonicalize or cse are not listed here, but are used throughout the pipeline to clean up the IR and enable further optimizations.

## Initial Pipeline
Input: StableHLO model, Output: Management and Worker Modules as linalg on memref
- [**stablehlo-target-independent-optimization**](https://openxla.org/stablehlo/generated/stablehlo_optimization_passes)
- [**inline**](https://mlir.llvm.org/docs/Passes/#-inline): Inline function calls to simplify the IR and enable further optimizations. For example ReLU activations are often called as separate functions, which get inlined to enable fusion with the preceding matmul.
- [**stablehlo-legalize-to-linalg**](https://openxla.org/stablehlo/generated/stablehlo_linalg_passes): Lower StableHLO operations to Linalg dialect.
- [**tile-and-fuse-linalg**](passes/tile-and-fuse-linalg.md): Tile and fuse on linalg on tensor level. Creates linalg ops offloadable to multiple worker cores.
- [**custom-bufferization**](passes/custom-bufferization.md): One-shot bufferization with custom settings. Bufferizes the tensors to memrefs
- [**buffer-results-to-out-params**](https://mlir.llvm.org/docs/Passes/#-drop-equivalent-buffer-results): Transform functions to use output parameters instead of returning results.
- [**outline-worker-core-computations**](passes/outline-worker-core-computations.md): Extract marked computations into separate functions.
- [**linearize-and-unroll-loops**](passes/linearize-and-unroll-loops.md): Linearize the loops over tiles and unroll them fully.
- [**infer-kernel-access-attributes**](passes/infer-kernel-access-attributes.md): Analyze kernel functions and annotate their arguments with access attributes (read, write, read_write), based on their usage within the kernel.
- [**insert-explicit-data-movements**](passes/insert-explicit-data-movements.md): Insert allocation, copy and deallocation operations for data movement between management and worker cores, for all kernel function arguments.
- [**bubble-up-kernel-calls**](passes/bubble-up-kernel-calls.md): Move kernel function calls together with their cast, alloc and copy-in operations as far up as possible. This increases parallelism.
- [**spm-buffer-reuse**](passes/spm-buffer-reuse.md): Analyze the liveness of buffers allocated in the scratchpad memory (SPM) and reuse them when possible to reduce the total SPM usage. Also analyze the possibility of removing copy operations if the same data is reused.
- [**static-spm-allocation**](passes/static-spm-allocation.md): For buffers allocated in the scratchpad memory (SPM) with a static size, annotate static address to the spm_alloc operations. Can later be replaced with address constant instead of dynamic allocation.
- [**assign-kernel-ids**](passes/assign-kernel-ids.md): Assign unique identifiers to each kernel function. Annotate the function and all its call sites with `multivic.kernel_id` attribute.
- [**expand-strided-metadata**](https://mlir.llvm.org/docs/Passes/#-expand-strided-metadata): Expand strided metadata for memref types. Necessary because kernel functions work with dynamic shapes.
- [**split-module**](passes/split-module.md): Split the module into a management core module and a worker core module. All kernel functions are moved to the worker core module. Everything else is put into the management core module.

## Management Core Pipeline
Input: Management Module as linalg on memref, Output: Management Module in llvm dialect
- [**export-schedule**](passes/export-schedule.md):(*optional*) Export the execution DAG into a JSON file.
- [**convert-linalg-to-affine-loops**](https://mlir.llvm.org/docs/Passes/#-convert-linalg-to-affine-loops): Lower Linalg operations to Affine dialect using loops.
- [**lower-affine**](https://mlir.llvm.org/docs/Passes/#-lower-affine): Lower Affine dialect operations to arith and scf dialects.
- [**convert-scf-to-cf**](https://mlir.llvm.org/docs/Passes/#-convert-scf-to-cf): Convert structured control flow (scf) operations to control flow (cf) operations.

Lowering to LLVM dialect:
- [**convert-arith-to-llvm**](https://mlir.llvm.org/docs/Passes/#-convert-arith-to-llvm): Lower arithmetic operations to LLVM dialect.
- [**convert-math-to-llvm**](https://mlir.llvm.org/docs/Passes/#-convert-math-to-llvm): Lower math operations to LLVM dialect.
- [**convert-cf-to-llvm**](https://mlir.llvm.org/docs/Passes/#-convert-cf-to-llvm): Lower control flow operations to LLVM dialect.
- [**convert-multivic-to-llvm**](passes/convert-multivic-to-llvm.md): Lower MultiVic specific operations (alloc_spm, dealloc_spm, ...) to function calls in LLVM dialect.
- [**finalize-memref-to-llvm**](https://mlir.llvm.org/docs/Passes/#-finalize-memref-to-llvm): Finalize the conversion of memref types to LLVM dialect.
- [**convert-func-to-llvm**](https://mlir.llvm.org/docs/Passes/#-convert-func-to-llvm): Lower function operations to LLVM dialect.
- [**lower-worker-calls-to-launch-commands**](passes/lower-worker-calls-to-launch-commands.md): Lower calls to worker core kernel functions into launch_kernel call with packed arguments and the assigned kernel ID.

Profile Hooking:
- [**insert-gem5-profiling-hooks**](passes/insert-gem5-profiling-hooks.md): 

Final Cleanup Passes:
- [**reconcile-unrealized-casts**](https://mlir.llvm.org/docs/Passes/#-reconcile-unrealized-casts): Simplify and eliminate unrealized conversion casts

## Worker Core Pipeline
Input: Worker Module as linalg on memref, Output: Worker Module in llvm dialect
- [**buffer-hoisitng**](https://mlir.llvm.org/docs/Passes/#-buffer-hoisting): Hoist buffer allocations to the entry block of functions to ensure proper allocation scope.
- [**promote-buffers-to-stack**](https://mlir.llvm.org/docs/Passes/#-promote-buffers-to-stack): Promote buffer allocations to stack allocations in kernel functions, for temporary buffers with a static size. Other buffers must be allocated by the management core. *Be careful with stack overflow on the worker core.* 
- [**convert-linalg-to-affine-loops**](https://mlir.llvm.org/docs/Passes/#-convert-linalg-to-affine-loops): Lower Linalg operations to Affine dialect using loops.
- [**lower-affine**](https://mlir.llvm.org/docs/Passes/#-lower-affine): Lower Affine dialect operations to arith and scf dialects.
- [**convert-scf-to-cf**](https://mlir.llvm.org/docs/Passes/#-convert-scf-to-cf): Convert structured control flow (scf) operations to control flow (cf) operations.

Lowering to LLVM dialect:
- [**convert-arith-to-llvm**](https://mlir.llvm.org/docs/Passes/#-convert-arith-to-llvm): Lower arithmetic operations to LLVM dialect.
- [**convert-math-to-llvm**](https://mlir.llvm.org/docs/Passes/#-convert-math-to-llvm): Lower math operations to LLVM dialect.
- [**convert-cf-to-llvm**](https://mlir.llvm.org/docs/Passes/#-convert-cf-to-llvm): Lower control flow operations to LLVM dialect.
- [**finalize-memref-to-llvm**](https://mlir.llvm.org/docs/Passes/#-finalize-memref-to-llvm): Finalize the conversion of memref types to LLVM dialect.
- [**convert-func-to-llvm**](https://mlir.llvm.org/docs/Passes/#-convert-func-to-llvm): Lower function operations to LLVM dialect.
- [**generate-kernel-wrappers**](passes/generate-kernel-wrappers.md): Generate wrapper functions for each kernel function to handle argument unpacking. Also generates the kernel_table to look up kernel wrappers by their assigned kernel IDs.

Final Cleanup Passes:
- [**reconcile-unrealized-casts**](https://mlir.llvm.org/docs/Passes/#-reconcile-unrealized-casts): Simplify and eliminate unrealized conversion casts

