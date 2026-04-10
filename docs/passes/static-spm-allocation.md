# StaticSPMAllocation Pass
The pass iterates over all spm_alloc operations and checks if the allocated buffer has a static size. If it does, it annotates the spm_alloc operation with a static address in the SPM. The addresses are assigned sequentially starting from a given offset. After a dealloc_spm operation, the memory region is considered free and can be reused for subsequent static "allocations". 

The annotated static address can later be used to insert instuctions handling constants instead of dynamic allocations, which reduces the runtime overhead. This pass should be run after buffer reuse analysis and optimization.
