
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
./build/mvm_compile <input_file>
```

- Use the `--intermediate-ir-dir=<dir>` option to dump the IR after each pass into the specified directory. Useful to see the effect of each pass.
- Use the `-debug-only=dialect-conversion` option to see debug output from the dialect conversion passes. Useful if a conversion fails.

## Dialects
Current Plan:
- ONNX-MLIR
- StableHLO
    - Optimization Pass: stablehlo-target-independent-optimization (https://openxla.org/stablehlo/generated/stablehlo_optimization_passes?hl=en)
    - Lowering Pass: stablehlo-legalize-to-linalg (https://openxla.org/stablehlo/generated/stablehlo_linalg_passes?hl=en)
- linalg
    - Optimization passes:
        - linalg-fuse-elementwise-ops: Fuse elementwise operations into their producers or consumers.
        - linalg-tile: Break down a large operation into a loop of smaller operations. Need to provide tile sizes.
    - Lowering pass:
        - convert-linalg-to-vector: Rewrite linalg operations to vector operations. Data movement is converted to vector.transfer operations.
- vector
- Refinement to riscv_v
- llvm

### Minimal set of dialects and passes for a end-to-end example
- Dialects:
    - StableHLO
    - linalg
    - memref
    - scf/cf
    - llvm

- Passes:
    - stablehlo-legalize-to-linalg
    - convert-linalg-to-loops
    - one-shot-bufferize (tensor -> memref)
    - convert-scf-to-cf (scf.loop -> CFG of basic blocks and branches)
    - (Collection of of passes to lower remaining dialects (func, cf, arith, memref) to llvm)
