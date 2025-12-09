# SplitModule Pass
Devides module into two nested modules: one for the management core and one for the worker cores. All functions annotated with the `multivic.worker_kernel` attribute are moved to the worker core module. All other functions and global variables remain in the management core module.

`memref.global` operations are are moved to the module where they are used. If a `memref.global` is used in both modules, it is cloned so that each module has its own copy.

In the management core module, calls to worker core kernel functions are replaced with declarations only. These stubs are generated to produce valid IR, but the actual calls are lowered later in the pipeline. The stubs are therefore marked with the `multivic.kernel_stub` attribute.
