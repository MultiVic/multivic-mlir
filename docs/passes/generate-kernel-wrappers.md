# GenerateKernelWrappers Pass
Runs on the worker core module after lowering to LLVM dialect. This pass generates wrapper functions for each kernel function to handle argument unpacking from a packed structure. The wrapper then calls the actual kernel function with the unpacked arguments.

For all pointers passed as arguments to the kernel functions, the wrapper functions will apply address translation as needed to convert from global memory addresses to local memory addresses on the worker cores. **Currently this address conversion is hardcoded in the pass.**

Additionally, it creates a `kernel_table` that maps kernel IDs to their corresponding wrapper functions. A `kernel_table_size` global variable is also generated to indicate the number of kernels available.
