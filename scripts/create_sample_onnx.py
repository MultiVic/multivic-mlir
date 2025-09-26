import onnx
from onnx import helper
from onnx import TensorProto
from onnx import checker
import numpy as np

X = helper.make_tensor_value_info('X', TensorProto.FLOAT, [1, 3, 32, 32])
Y = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [1, 3, 32, 32])
Z = helper.make_tensor_value_info('Z', TensorProto.FLOAT, [1, 3, 32, 32])

node_def = helper.make_node(
    'Add',
    inputs=['X', 'Y'],
    outputs=['Z'],
)

graph_def = helper.make_graph(
    [node_def],
    'add_op_model',
    [X, Y],
    [Z],
)

model_def = helper.make_model(graph_def, producer_name='onnx-example')

checker.check_model(model_def)

onnx.save(model_def, 'add_op_model.onnx')