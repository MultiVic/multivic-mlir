from torch.export import export
import torch
import torch.nn as nn
import torchax as tx
import torchax.export

class SampleModel(nn.Module):
    def __init__(self):
        super(SampleModel, self).__init__()

    def forward(self, x, y):
        return x + y
    
model = SampleModel()
x = torch.randn(1, 3, 32, 32)
y = torch.randn(1, 3, 32, 32)
sample_input = (x, y)
output = model(*sample_input)
exported_model = export(model, sample_input)

weights, stablehlo = tx.export.exported_program_to_stablehlo(exported_model)

with open("data/test-input/add_op_stablehlo.mlir", "w") as f:
    f.write(stablehlo.mlir_module())
