# OutlineWorkerCoreComputations Pass
Extract all operations marked with the `multivic.target = #multivic.target<worker_core>` attribute into separate functions. The newly created functions represent the computations that will be executed on the worker cores. The original operations are replaced with calls to the newly created functions.

Constants and trivial dependencies, like empty tensors are cloned into the new functions. Other dependencies are added as additional arguments and passed to the newly created functions.

Kernel functions are marked with `multivic.worker_kernel` and `llvm.bareptr` attributes. This marks them for later passes in the pipeline and indicates that all arguments are passed as bare pointers.

The function arguments are marked with argument attributes to indicate whether they are input, output or input-output arguments. `multivic.access` is set to `read`, `write` or `read_write` accordingly. This information is used in later passes to only insert the necessary data movement operations between management and worker cores.
