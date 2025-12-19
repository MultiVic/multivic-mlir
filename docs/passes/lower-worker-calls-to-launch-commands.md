# LowerWorkerCallsToLaunchCommands Pass
Replaces all calls to kernel stubs with calls to a `launch_kernel(uint32_t kernel_id, void *args_ptr, size_t args_size)` function, packing the arguments into a struct and passing the assigned kernel ID.
The kernel calls are identified, if they have the `multivic.kernel_id` attribute.

All arguments which are pointers are converted to the local address space of the worker core. The pass inserts the operations for this translation. The offset is computed from the addresses specified in the hwconfig file, at compile time and put into the IR as a constant.

The kernel stubs marked with the `multivic.kernel_stub` attribute are no longer needed and are removed from the module in this pass.
