# OutlineWorkerCoreComputations Pass
Extract all linalg operations marked with the `multivic.worker_core_id` attribute into separate functions. The newly created functions represent the computations that will be executed on the worker cores. The original operations are replaced with calls to the newly created functions.

Constants and trivial dependencies, like empty tensors are cloned into the new functions. Other dependencies are added as additional arguments and passed to the newly created functions.

Kernel functions are marked with the `multivic.worker_kernel` attribute.
The `multivic.worker_core_id` attribute is removed from the original operations after outlining and added to the call sites to indicate which worker core should execute the outlined function.

The created kernel functions are generalized to accept dynamic shapes by replacing static dimensions with dynamic ones. Casts are added at the call sites to convert the original static shapes to dynamic shapes expected by the kernel functions. This allows the kernel functions to be reused for different input sizes without needing to create separate functions for each size.

Before creating a new kernel function, the pass checks if an identical kernel function already exists. If a matching function is found, it reuses the existing function instead of creating a new one. 
