"""Create a tiny fixed-shape ONNX model for SS928 runtime compatibility testing."""

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def main():
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 32])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 1, 1])
    weights = np.ones((4, 3, 3, 3), dtype=np.float32) * 0.01
    bias = np.zeros((4,), dtype=np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Conv", ["images", "weights", "bias"], ["conv"], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["conv"], ["relu"]),
            helper.make_node("GlobalAveragePool", ["relu"], ["output"]),
        ],
        "ss928_runtime_probe",
        [x],
        [y],
        [numpy_helper.from_array(weights, "weights"), numpy_helper.from_array(bias, "bias")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 7
    onnx.checker.check_model(model)
    onnx.save(model, "runtime_probe.onnx")


if __name__ == "__main__":
    main()
