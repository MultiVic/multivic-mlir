# GenerateKernelWrappers Pass
Runs on the worker core module after lowering to LLVM dialect. This pass generates wrapper functions for each kernel function to handle argument unpacking from a packed structure. The wrapper then calls the actual kernel function with the unpacked arguments.

Additionally, it creates a `kernel_table` that maps kernel IDs to their corresponding wrapper functions. A `kernel_table_size` global variable is also generated to indicate the number of kernels available.
