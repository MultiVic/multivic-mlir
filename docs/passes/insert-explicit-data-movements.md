# InsertExplicitDataMovements Pass
Adds allocation, deallocation, and copy operations for explicit data movements between management and worker cores. These operations are inserted around kernel function calls.
`multivic.alloc_spm` and `multivic.dealloc_spm` are used for memory management. Data transfers are handled using standard `memref.copy` operations.

Data is copied to the scratchpad for all input arguments of kernel functions before the call, output arguments are copied back to main memory after the call. The access mode for the arguments is annotated in a previous pass. If an argument is not annotated, read_write access is assumed, copy-in and copy-out operations are performed (safe default).

Strided memref types are canonicalized before inserting data movement operations to ensure correct memory layout during copies. Casts are added as needed to convert between original and canonicalized types.
