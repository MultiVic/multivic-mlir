# ConvertMultivicToLLVM Pass
Converts multivic dialect operations to LLVM dialect function calls.
**Must run on the management module, because allocation and deallocation of SPM is managed there.**

`multivic.alloc_spm` is converted to a call to the function `alloc_spm(size_t size_bytes)`, and `multivic.dealloc_spm` is converted to a call to the function `free_spm(void *ptr)`.
