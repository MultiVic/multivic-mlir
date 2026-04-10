# ConvertMultivicToLLVM Pass
Converts multivic dialect operations to LLVM dialect function calls.
**Must run on the management module, because allocation and deallocation of SPM is managed there.**

- `multivic.alloc_spm` -> `alloc_spm(size_t size_bytes, uint16_t core_id)`
- `multivic.dealloc_spm` -> `free_spm(void *ptr, uint16_t core_id)`
- `multivic.wait_worker` -> `wait_for_kernel_completion(uint16_t core_id)`

If the `multivic.alloc_spm` is annotated with a static address, the `alloc_spm` call is replaced with an address constant. The respective deallocation is removed, because static buffers do not need to be deallocated.
