# InferKernelAccessAttributes Pass
Analyze kernel functions and annotate their arguments with access attributes (read, write, read_write), based on their usage within the kernel.

Iterates over all users of the kernel function arguments to determine how each argument is accessed. Currently the following operations are considered:
- `memref.load`: indicates a read access
- `memref.store`: indicates a write access
- `memref.copy`: used as source indicates a read access, used as destination indicates a write access
- linalg operations: the access type is inferred based on the semantics of the specific linalg operation.

For all other operations read_write access is assumed, as a conservative default.
`memref.cast` and `memref.subview` operations are traversed to find the actual access operations on the underlying memref. These operations are transparent and do not affect the access type.
