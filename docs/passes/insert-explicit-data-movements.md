# InsertExplicitDataMovements Pass
Adds allocation, deallocation, and copy operations for explicit data movements between management and worker cores. These operations are inserted around kernel function calls.
`multivic.alloc_spm` and `multivic.dealloc_spm` are used for memory management. Data transfers are handled using standard `memref.copy` operations.
Before copying the results back to main memory, a synchronization operation `multivic.wait_worker` is inserted to ensure that the worker core has completed its computations.

Data is copied to the scratchpad for all input arguments of kernel functions before the call, output arguments are copied back to main memory after the call. The access mode for the arguments is annotated in a previous pass. If an argument is not annotated, read_write access is assumed, copy-in and copy-out operations are performed (safe default).

The kernel functions use dynamic shapes for all memref arguments to accommodate varying sizes. This is handled in a previous pass, which inserts casts to dynamic shapes before the kernel function calls. This pass looks through the casts to determine the actual sizes for allocation and copy operations.
