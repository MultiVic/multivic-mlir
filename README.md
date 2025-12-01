
# MultiVic-MLIR
## Build
```bash
git clone --recurse-submodules git@essgitlab.fzi.de:ecs/ai-accelerators/vicuna/multivic-mlir.git

cd multivic-mlir
mkdir build

# Configure the project with CMake
cmake -G Ninja -B build/

# Build the project
cmake --build build/
```

## Use the compiler
```bash
./build/mvm_compile <options> <input_file (stablehlo)>
```

### CLI Options
- `--intermediate-ir-dir=<dir>`: Dump the IR after each pass into the specified directory. As a side effect, multithreading of mvm_compile is disabled, to enable the generation of intermediate IRs.
- `-o`: Output path and filename for the generated object file. **Required.**
- `--target=<target>`: Specify the target architecture for code generation. Supported targets are `host` (default), `riscv32-baremetal` and `multivic`. `multivic` enables all the hardware specific compilations. The other targets compile for single-core execution and are only for testing purposes.


## Lowering Pipeline

1. Input Dialect: StableHLO, Lower to linalg on Tensors
2. Use custom multivic dialect and transformation passes to split computations from data movement
3. Bufferize to linalg on memref
4. Lower to LLVM Dialect, consists of multiple steps:
    - linalg to affine loops
    - affine to scf (structured control flow)
    - scf to cf
    - request-c-wrappers
    - arith to llvm
    - math to llvm
    - cf to llvm
    - memref to llvm
    - canonicalize

5. After exiting the MLIR framework in the llvm dialect, convert to LLVM IR.
6. Use LLVM to generate target-specific object code.
