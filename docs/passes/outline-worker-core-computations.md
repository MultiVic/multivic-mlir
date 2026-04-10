# OutlineWorkerCoreComputations Pass
The pass iterates over the tile loops and identifies the operations that should be moved onto the worker cores and the operations that should remain on the management core. 

For the operations to move, the pass identifies all arguments and captures, that need to become an argument of the outlined kernel function. 

The kernel function is then generated, the operations are moved into the kernel function and replaced with a call to the new function.
If multiple tiles have the same computations, only one kernel function is generated and all tiles call the same function. 
