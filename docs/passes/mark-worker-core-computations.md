# MarkWorkerCoreComputations Pass
Marks all computations that should be executed on the worker cores with `multivic.target = #multivic.target<worker_core>` attribute.

For now every linalg operation is marked as a worker core computation. In the future this pass can be extended to use more sophisticated heuristics to decide which computations should be executed on the worker cores vs the management core.
