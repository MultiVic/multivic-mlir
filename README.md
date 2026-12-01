# MultiVic-MLIR

> [!NOTE]
> This is the release of the MultiVic MLIR compiler, in the version used in the IEEE MCSOC 2026 publication "Compilation of Neural Networks for Time-Predictable Multicore Processors with Local Memories".
> The compiler is being further developed in the background. A full open-source releas is planned for the future.
 
> [!NOTE]
> If you have any questions, please open an issue.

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

## Compiler Flow
The compiler takes StableHLO files as input and generates object files. First MLIR passes are applied optimizing the model and lowering down to the LLVM dialect. The LLVM dialect is then converted to LLVM IR and compiled to object files using the LLVM backend.

The MLIR pipeline is described in [here](docs/pipeline.md). Custom passes are documented in `docs/passes/`.

### CLI Options
- `--intermediate-ir-dir=<dir>`: Dump the IR after each pass into the specified directory. As a side effect, multithreading of mvm_compile is disabled, to enable the generation of intermediate IRs.
- `-o`: Output directory for the generated object file(s). **Required.**
- `--target=<target>`: Specify the target architecture for code generation. Supported targets are `host` (default), `riscv32-baremetal` and `multivic`. `multivic` enables all the hardware specific compilations. The other targets compile for single-core execution and are only for testing purposes.


## Scripts
The `scripts/create_sample_stablehlo.py` script is provided to create sample StableHLO files for testing the compiler. It generates a StableHLO file containing a simple computation graph, using pytorch and jax. The model weights are stored in the StableHLO file. Additionally the script generates a mainfest C header file, which contains metadata about the model, such as input and output shapes.

### Usage
```bash
cd scripts
python3 -m venv venv # Create virtual environment

source venv/bin/activate # Activate virtual environment
pip install -r requirements.txt # Install dependencies

python create_sample_stablehlo.py --output_prefix <output_prefix> --model <model_name>
```
Output files will be created with the specified `<output_prefix>`, e.g., data/test-input/add_op will create `data/test-input/add_op_stablehlo.mlir` and `data/test-input/add_op_manifest.h`.

Currently supported models are:
- add: Element-wise addition of two tensors.
- conv: Single 2D convolution layer.
- resnet18: ResNet-18 image classification model.

