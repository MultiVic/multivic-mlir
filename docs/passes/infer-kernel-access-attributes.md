# InferKernelAccessAttributes Pass
Analyze kernel functions and annotate their arguments with access attributes (read, write, read_write, scalar, scratch), based on their usage within the kernel.
Scalar arguments are not considered for data movement and are passed as immediate values. Scratch arguments are used for temporary buffers allocated in the scratchpad memory (SPM) by the worker cores. These arguments only need to be allocated and deallocated, but do not require data movement between main memory and the SPM.


Iterates over all users of the kernel function arguments to determine how each argument is accessed. Currently the following operations are considered:
- `memref.load`: indicates a read access
- `memref.store`: indicates a write access
- `memref.copy`: used as source indicates a read access, used as destination indicates a write access
- linalg operations: the access type is inferred based on the semantics of the specific linalg operation.

For all other operations read_write access is assumed, as a conservative default.
Transparent operations like `memref.cast` and `memref.subview` are traversed to find the defining operation of the underlying memref.
