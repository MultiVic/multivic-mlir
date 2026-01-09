from torch.export import export
import torch
import torch.nn as nn
import torchax as tx
import torchax.export
import argparse
import jax
import jax.numpy as jnp
from pathlib import Path

class AddModel(nn.Module):
    def __init__(self):
        super(AddModel, self).__init__()

    def forward(self, x, y):
        return x + y
    
class ConvModel(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvModel, self).__init__()
        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        # Initialize the weights with 0.5 for testing, bias with 0.0
        nn.init.constant_(self.conv.weight, 0.5)
        nn.init.constant_(self.conv.bias, 0.0)

        # gauss_kernel = torch.tensor(
        #     [[
        #     [ [1., 2., 1.],
        #       [2., 4., 2.],
        #       [1., 2., 1.] ]
        #     ]]
        # ) / 16.0
        # self.conv.weight.data.copy_(gauss_kernel)
        # self.conv.bias.data.zero_()

    def forward(self, x):
        return self.conv(x)

def main(args):
    if args.model == "add":
        model = AddModel()
        x = torch.randn(1, 1, 16, 16)
        y = torch.randn(1, 1, 16, 16)
        sample_input = (x, y)

    elif args.model == "conv":
        model = ConvModel(1, 1)
        x = torch.arange(32 * 32, dtype=torch.float32).reshape(1, 1, 32, 32)
        sample_input = (x,)

    elif args.model == "large_conv":
        model = ConvModel(3, 16, stride=2)
        x = torch.arange(3*224*224, dtype=torch.float32).reshape(1, 3, 224, 224)
        sample_input = (x,)
    
    elif args.model == "resnet18":
        from torchvision.models import resnet18
        model = resnet18()
        x = torch.randn(1, 3, 224, 224)
        sample_input = (x,)
        
    else:
        raise ValueError("Unsupported model type")
    
    export_via_jax(model, sample_input, args.output_prefix, print_sample=args.print_sample)
    export_manifest(
        [list(inp.shape) for inp in sample_input],
        [list(model(*sample_input).shape)],
        args.output_prefix
    )


def to_c_type(numpy_dtype):
    """Maps NumPy dtype to a C type string."""
    dtype_map = {
        'float32': 'float',
        'float64': 'double',
        'int8': 'int8_t',
        'int16': 'int16_t',
        'int32': 'int32_t',
        'int64': 'int64_t',
        'uint8': 'uint8_t',
        'uint16': 'uint16_t',
        'uint32': 'uint32_t',
        'uint64': 'uint64_t',
    }
    return dtype_map.get(str(numpy_dtype), 'unknown_t')


def export_manifest(input_shapes, output_shapes, filename_prefix):
    max_dims = max(
        max(len(shape) for shape in input_shapes),
        max(len(shape) for shape in output_shapes)
    )

    # Write the manifest header file
    header_filename = f"{filename_prefix}_manifest.h"
    header_guard = "_" + Path(filename_prefix).name.replace('-', '_').upper() + "_MANIFEST_H"

    with open(header_filename, "w") as f_header:
        f_header.write(f"#ifndef {header_guard}\n")
        f_header.write(f"#define {header_guard}\n\n")
        f_header.write("#include <stddef.h>\n")
        f_header.write("#include <stdint.h>\n")
        f_header.write("#include \"mvm_management_runtime.h\"\n\n")
        
        f_header.write("// IMPORTANT: This file is auto-generated. Do not edit manually.\n\n")

        f_header.write(f"#define MAX_DIMS {max_dims}\n\n")

        # Write input and output tensor shapes
        f_header.write(f"#define NUM_INPUTS {len(input_shapes)}\n")
        f_header.write(f"#define NUM_OUTPUTS {len(output_shapes)}\n\n")

        f_header.write("size_t input_shapes[NUM_INPUTS][MAX_DIMS] = {\n")
        for shape in input_shapes:
            shape_str = ", ".join(map(str, shape))
            padded_shape = shape_str + ", " + ", ".join(["1"] * (max_dims - len(shape)))
            f_header.write(f"    {{{padded_shape}}},\n")
        f_header.write("};\n\n")

        f_header.write("size_t output_shapes[NUM_OUTPUTS][MAX_DIMS] = {\n")
        for shape in output_shapes:
            shape_str = ", ".join(map(str, shape))
            padded_shape = shape_str + ", " + ", ".join(["1"] * (max_dims - len(shape)))
            f_header.write(f"    {{{padded_shape}}},\n")
        f_header.write("};\n\n")

        # Declare model function
        f_header.write("extern void _mlir_ciface_model(")
        arg_list = []
        for i in range(len(input_shapes)):
            arg_list.append(f"MemRefDescriptor* input{i}")
        for i in range(len(output_shapes)):
            arg_list.append(f"MemRefDescriptor* output{i}")
        f_header.write(", ".join(arg_list))
        f_header.write(");\n\n")

        f_header.write(f"#endif // {header_guard}\n")


def export_via_jax(model, sample_input, filename_prefix, print_sample=False):
    output = model(*sample_input)
    if print_sample:
        print("Sample input:", sample_input)
        print("Sample output:", output)
    
    weights, jfunc = tx.extract_jax(model)

    def jfunc_inlined(args):
        return jfunc(weights, args)

    torch_to_jax_dtype = {
        torch.float16: jnp.float16,
        torch.float32: jnp.float32,
        torch.float64: jnp.float64,
        torch.bfloat16: jnp.bfloat16,
        torch.int8: jnp.int8,
        torch.int16: jnp.int16,
        torch.int32: jnp.int32,
        torch.int64: jnp.int64,
        torch.uint8: jnp.uint8,
        torch.bool: jnp.bool_,
    }

    def to_shape_dtype(tensor):
        try:
            dtype = torch_to_jax_dtype[tensor.dtype]
        except KeyError as exc:
            raise ValueError(f"Unsupported input dtype: {tensor.dtype}") from exc
        return jax.ShapeDtypeStruct(tensor.shape, dtype)

    shape_dtype_inputs = tuple(to_shape_dtype(tensor) for tensor in sample_input)
    structured_inputs = shape_dtype_inputs[0] if len(shape_dtype_inputs) == 1 else shape_dtype_inputs

    stablehlo = jax.export.export(jax.jit(jfunc_inlined))(structured_inputs)
    
    with open(f"{filename_prefix}_stablehlo.mlir", "w") as f:
        f.write(stablehlo.mlir_module())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create sample StableHLO files from PyTorch models.")
    parser.add_argument("--model", type=str, choices=["add", "conv", "large_conv", "resnet18"], required=True, help="The model to export.")
    parser.add_argument("--output_prefix", type=str, required=True, help="Prefix for the output StableHLO file.")
    parser.add_argument("--print-sample", action="store_true", help="Print sample input and output tensors.")

    args = parser.parse_args()

    main(args)
