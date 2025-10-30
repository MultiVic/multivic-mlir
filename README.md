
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

## Test

## Dialects
Current Plan:
- ONNX-MLIR
- StableHLO
    - Optimization Pass: stablehlo-target-independent-optimization (https://openxla.org/stablehlo/generated/stablehlo_optimization_passes?hl=en)
    - Lowering Pass: stablehlo-legalize-to-linalg (https://openxla.org/stablehlo/generated/stablehlo_linalg_passes?hl=en)
- linalg
- vector
- Refinement to riscv_v
- llvm