from torch.export import export
import torch
import torch.nn as nn
import torchax as tx
import torchax.export
import argparse

class AddModel(nn.Module):
    def __init__(self):
        super(AddModel, self).__init__()

    def forward(self, x, y):
        return x + y
    
class ConvModel(nn.Module):
    def __init__(self):
        super(ConvModel, self).__init__()
        self.conv = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding=1)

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
        x = torch.randn(1, 3, 224, 224)
        sample_input = (x,)
    
    elif args.model == "resnet18":
        from torchvision.models import resnet18
        model = resnet18()
        x = torch.randn(1, 3, 224, 224)
        sample_input = (x,)
        
    else:
        raise ValueError("Unsupported model type")
    
    export_model_as_stablehlo(model, sample_input, args.output_prefix)


def export_model_as_stablehlo(model, sample_input, filename_prefix):
    exported_model = export(model, sample_input)
    weights, stablehlo = tx.export.exported_program_to_stablehlo(exported_model)
    with open(f"{filename_prefix}_stablehlo.mlir", "w") as f:
        f.write(stablehlo.mlir_module())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create sample StableHLO files from PyTorch models.")
    parser.add_argument("--model", type=str, choices=["add", "conv", "resnet18"], required=True, help="The model to export.")
    parser.add_argument("--output_prefix", type=str, required=True, help="Prefix for the output StableHLO file.")

    args = parser.parse_args()

    main(args)
