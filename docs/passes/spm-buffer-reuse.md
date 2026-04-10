# SPMBufferReuse Pass
Analyzes the liveness of SPM buffers from allocation to deallocation. If a second buffer of the same size is allocated while the first buffer is not live anymore, the allocation of the second buffer can be replaced with a reuse of the first buffer. The deallocation of the first buffer replaces the deallocation of the second buffer. 
This reduces the number of allocation and deallocation operations, which reduces the execution time if the allocations are dynamic. 

If the same data can be reused for two kernel executions, for example the weights of two consecutive convolution operations, the copy operation is also removed, together with the buffer allocation for the second kernel. 
