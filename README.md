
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
- linalg
- vector
- Refinement to riscv_v
- llvm