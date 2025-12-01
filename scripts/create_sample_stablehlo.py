from torch.export import export
import torch
import torch.nn as nn
import torchax as tx
import torchax.export
import argparse
from pathlib import Path

class AddModel(nn.Module):
    def __init__(self):
        super(AddModel, self).__init__()

    def forward(self, x, y):
        return x + y
    
class ConvModel(nn.Module):
    def __init__(self):
        super(ConvModel, self).__init__()
        self.conv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, stride=1, padding=1)
        gauss_kernel = torch.tensor(
            [[
            [ [1., 2., 1.],
              [2., 4., 2.],
              [1., 2., 1.] ]
            ]]
        ) / 16.0
        self.conv.weight.data.copy_(gauss_kernel)
        self.conv.bias.data.zero_()

    def forward(self, x):
        return self.conv(x)

def main(args):
    if args.model == "add":
        model = AddModel()
        x = torch.randn(1, 3, 32, 32)
        y = torch.randn(1, 3, 32, 32)
        sample_input = (x, y)

    elif args.model == "conv":
        model = ConvModel()
        x = torch.randn(1, 1, 32, 32)
        sample_input = (x,)
    
    elif args.model == "resnet18":
        from torchvision.models import resnet18
        model = resnet18()
        x = torch.randn(1, 3, 224, 224)
        sample_input = (x,)
        
    else:
        raise ValueError("Unsupported model type")
    
    export_model_as_stablehlo(model, sample_input, args.output_prefix)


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


def export_weights_and_manifest(named_parameters_iterator, filename_prefix, input_shape, output_shape, num_inputs):
    weights_list = list(named_parameters_iterator)

    current_offset = 0
    max_dims = max(len(input_shape), len(output_shape)) # To track the maximum number of dimensions
    manifest_entries = []

    if weights_list:
        # Write the weights as a binary blob
        with open(f"{filename_prefix}_weights.bin", "wb") as f_weight_bin:
            for key, tensor in weights_list:

                tensor_np = tensor.cpu().detach().numpy()
                tensor_bytes = tensor_np.tobytes()
                f_weight_bin.write(tensor_bytes)

                shape = list(tensor_np.shape)
                dtype = to_c_type(tensor_np.dtype)

                manifest_entries.append({
                    "name": key,
                    "shape": shape,
                    "num_dims": len(shape),
                    "dtype": dtype,
                    "offset": current_offset,
                    "size": len(tensor_bytes)
                })

                current_offset += len(tensor_bytes)
                max_dims = max(max_dims, len(shape))


    # Write the manifest header file
    total_weights_size = current_offset
    header_filename = f"{filename_prefix}_manifest.h"
    header_guard = "_" + Path(filename_prefix).name.replace('-', '_').upper() + "_MANIFEST_H"

    with open(header_filename, "w") as f_header:
        f_header.write(f"#ifndef {header_guard}\n")
        f_header.write(f"#define {header_guard}\n\n")
        f_header.write("#include <stddef.h>\n")
        f_header.write("#include <stdint.h>\n\n")

        f_header.write("// IMPORTANT: This file is auto-generated. Do not edit manually.\n\n")

        f_header.write(f"#define MAX_DIMS {max_dims}\n\n")

        # Write input and output tensor shapes

        input_shape_str = ", ".join(map(str, input_shape))
        f_header.write(f"size_t input_shape[{max_dims}] = {{{input_shape_str}}};\n")
        output_shape_str = ", ".join(map(str, output_shape))
        f_header.write(f"size_t output_shape[{max_dims}] = {{{output_shape_str}}};\n\n")

        f_header.write(f"// Total size of the weight blob in bytes.\n")
        f_header.write(f"#define TOTAL_WEIGHTS_SIZE {total_weights_size}\n\n")

        f_header.write("// A struct to describe a single weight tensor in the binary blob.\n")
        f_header.write("typedef struct {\n")
        f_header.write("    const char* name;          // The name of the tensor (e.g., \"conv.weight\")\n")
        f_header.write("    const char* dtype;         // C data type of the tensor (e.g., \"float\")\n")
        f_header.write("    size_t      offset;        // Byte offset from the start of the binary blob\n")
        f_header.write("    size_t      size_bytes;    // Total size of the tensor in bytes\n")
        f_header.write("    int         num_dims;      // The number of dimensions (rank of the tensor)\n")
        f_header.write(f"    size_t      shape[{max_dims}];      // The shape of the tensor\n")
        f_header.write("} TensorInfo;\n\n")

        f_header.write(f"#define NUM_MODEL_TENSORS {len(manifest_entries)}\n\n")
        f_header.write("// Array containing metadata for all tensors.\n")
        f_header.write("static const TensorInfo model_tensors[NUM_MODEL_TENSORS] = {\n")

        for i, entry in enumerate(manifest_entries):
            shape_str = ", ".join(map(str, entry['shape']))
            # Pad the shape array with zeros up to max_dims
            if entry['num_dims'] < max_dims:
                shape_str += ", " + ", ".join(["0"] * (max_dims - entry['num_dims']))
            
            f_header.write(f"    {{\"{entry['name']}\", \"{entry['dtype']}\", {entry['offset']}, {entry['size']}, {entry['num_dims']}, {{{shape_str}}}}}")
            if i < len(manifest_entries) - 1:
                f_header.write(",\n")
            else:
                f_header.write("\n")

        f_header.write("};\n\n")

        f_header.write("typedef struct {\n")
        f_header.write("    void *allocatedPtr;\n")
        f_header.write("    void *alignedPtr;\n")
        f_header.write("    size_t offset;\n")
        f_header.write(f"    size_t sizes[{max_dims}];\n")
        f_header.write(f"    size_t strides[{max_dims}];\n")
        f_header.write("} MemRefDescriptor;\n\n")

        model_parameters_str = ""
        for i, entry in enumerate(manifest_entries):
            model_parameters_str += f"MemRefDescriptor *{entry['name'].replace('.', '_')}, "
        # Add all input tensors
        for i in range(num_inputs):
            model_parameters_str += f"MemRefDescriptor *input{i+1}, "
        # Add single output tensor
        model_parameters_str += "MemRefDescriptor *output"

        f_header.write(f"extern void _mlir_ciface_model({model_parameters_str});\n\n")

        f_header.write(f"#endif // {header_guard}\n")


def export_model_as_stablehlo(model, sample_input, filename_prefix):
    exported_model = export(model, sample_input)
    _, stablehlo = tx.export.exported_program_to_stablehlo(exported_model)
    with open(f"{filename_prefix}_stablehlo.mlir", "w") as f:
        f.write(stablehlo.mlir_module())

    # Get input and output shapes
    with torch.no_grad():
        if isinstance(sample_input, tuple):
            num_inputs = len(sample_input)
            output = model(*sample_input)
            input_shape = list(sample_input[0].shape)  # still using first input shape
        else:
            num_inputs = 1
            output = model(sample_input)
            input_shape = list(sample_input.shape)
        
        output_shape = list(output.shape) if hasattr(output, 'shape') else None

    export_weights_and_manifest(model.named_parameters(), filename_prefix, input_shape, output_shape, num_inputs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create sample StableHLO files from PyTorch models.")
    parser.add_argument("--model", type=str, choices=["add", "conv", "resnet18"], required=True, help="The model to export.")
    parser.add_argument("--output_prefix", type=str, required=True, help="Prefix for the output StableHLO file.")

    args = parser.parse_args()

    main(args)
