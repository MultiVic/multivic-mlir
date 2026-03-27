from torch.export import export
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchax as tx
import torchax.export
import argparse
import jax
import jax.numpy as jnp
import numpy as np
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

class DWConvModel(nn.Module):
    def __init__(self, inp, stride=1):
        super(DWConvModel, self).__init__()
        self.conv = nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False)

    def forward(self, x):
        return self.conv(x)

class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, 5, padding=2) # input: 1x28x28 -> output: 6x28x28
        self.conv2 = nn.Conv2d(6, 16, 5) # input: 6x14x14 -> output: 16x10x10
        self.fc1 = nn.Linear(16*5*5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2,2) # output: 6x14x14
        x = F.max_pool2d(F.relu(self.conv2(x)), 2,2) # output: 16x5x5
        x = x.view(-1, self.num_flat_features(x)) # output: 16*5*5
        x = F.relu(self.fc1(x)) # output: 120
        x = F.relu(self.fc2(x)) # output: 84
        x = self.fc3(x) # output: 10
        return x

    def num_flat_features(self, x):
        """
        Get the number of features in a batch of tensors 'x'
        """
        size = x.size()[1:]
        return np.prod(size)

class MobileNetV1(nn.Module):
    def __init__(self, ch_in, n_classes):
        super(MobileNetV1, self).__init__()

        def conv_bn(inp, oup, stride):
            return nn.Sequential(
                nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
                nn.BatchNorm2d(oup),
                nn.ReLU(inplace=True)
                )

        def conv_dw(inp, oup, stride):
            return nn.Sequential(
                # dw
                nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
                nn.BatchNorm2d(inp),
                nn.ReLU(inplace=True),

                # pw
                nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
                nn.ReLU(inplace=True),
                )

        self.model = nn.Sequential(
            conv_bn(ch_in, 32, 2),
            conv_dw(32, 64, 1),
            conv_dw(64, 128, 2),
            conv_dw(128, 128, 1),
            conv_dw(128, 256, 2),
            conv_dw(256, 256, 1),
            conv_dw(256, 512, 2),
            conv_dw(512, 512, 1),
            conv_dw(512, 512, 1),
            conv_dw(512, 512, 1),
            conv_dw(512, 512, 1),
            conv_dw(512, 512, 1),
            conv_dw(512, 1024, 2),
            conv_dw(1024, 1024, 1),
            nn.AdaptiveAvgPool2d(1)
        )
        self.fc = nn.Linear(1024, n_classes)

    def forward(self, x):
        x = self.model(x)
        x = x.view(-1, 1024)
        x = self.fc(x)
        return x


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
    elif args.model == "lenet5":
        model = LeNet()
        x = torch.arange(1 * 28 * 28, dtype=torch.float32).reshape(1, 1, 28, 28)
        sample_input = (x,)
    elif args.model == "mobilenet_v3_small":
        from torchvision.models import mobilenet_v3_small
        model = mobilenet_v3_small()
        x = torch.randn(1, 3, 224, 224)
        sample_input = (x,)
    elif args.model == "mobilenet_v1":
        model = MobileNetV1(3, 1000)
        # Initialize weights with random values
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                # Use random initialization for gamma (weight) and beta (bias)
                nn.init.uniform_(m.weight, 0.5, 1.5)  # Random values between 0.5 and 1.5
                nn.init.uniform_(m.bias, -0.5, 0.5)   # Random values between -0.5 and 0.5
                # Initialize running statistics with non-trivial values
                nn.init.uniform_(m.running_mean, -0.5, 0.5)  # Random mean
                nn.init.uniform_(m.running_var, 0.5, 2.0)    # Random variance > 0
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
        x = torch.arange(3*224*224, dtype=torch.float32).reshape(1, 3, 224, 224)
        sample_input = (x,)
    elif args.model == "dw_conv":
        model = DWConvModel(16)
        x = torch.arange(16*32*32, dtype=torch.float32).reshape(1, 16, 32, 32)
        sample_input = (x,)
    elif args.model == "conv_set":
        export_set_of_convs(args.output_prefix)
        return
    else:
        raise ValueError("Unsupported model type")
    
    model.eval()
    export_via_jax(model, sample_input, args.output_prefix, print_sample=args.print_sample)
    export_manifest(
        [list(inp.shape) for inp in sample_input],
        [list(model(*sample_input).shape)],
        args.output_prefix
    )

def export_set_of_convs(filename_prefix):
    conv_configs = [ # (HW input, C_in, C_out, kernel_size, padding, stride)
        (224, 3, 32, 3, 1, 1),
        (224, 3, 32, 3, 1, 2),
        (224, 3, 96, 3, 0, 2),
        (28, 256, 256, 1, 0, 1),
        (26, 64, 192, 5, 1, 1),
        (224, 3, 64, 7, 3, 2),
        (14, 512, 512, 3, 1, 1),
        (56, 256, 256, 3, 1, 1),
    ]

    for idx, (hw, c_in, c_out, kernel_size, padding, stride) in enumerate(conv_configs):
        model = ConvModel(c_in, c_out, kernel_size=kernel_size, stride=stride, padding=padding)
        x = torch.randn(1, c_in, hw, hw)
        sample_input = (x,)
        model.eval()
        export_via_jax(model, sample_input, f"{filename_prefix}_conv_{idx}")
        export_manifest(
            [list(inp.shape) for inp in sample_input],
            [list(model(*sample_input).shape)],
            f"{filename_prefix}_conv_{idx}"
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
    parser.add_argument("--model", type=str, choices=["add", "conv", "large_conv", "resnet18", "lenet5", "mobilenet_v3_small", "mobilenet_v1", "dw_conv", "conv_set"], required=True, help="The model to export.")
    parser.add_argument("--output_prefix", type=str, required=True, help="Prefix for the output StableHLO file.")
    parser.add_argument("--print-sample", action="store_true", help="Print sample input and output tensors.")

    args = parser.parse_args()

    main(args)
