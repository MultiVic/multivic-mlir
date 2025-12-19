# ConvertMultivicToLLVM Pass
Converts multivic dialect operations to LLVM dialect function calls.
**Must run on the management module, because allocation and deallocation of SPM is managed there.**

- `multivic.alloc_spm` -> `alloc_spm(size_t size_bytes, uint16_t core_id)`
- `multivic.dealloc_spm` -> `free_spm(void *ptr, uint16_t core_id)`
- `multivic.wait_worker` -> `wait_for_kernel_completion(uint16_t core_id)`
