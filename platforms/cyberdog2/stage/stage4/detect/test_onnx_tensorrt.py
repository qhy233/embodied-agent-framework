#!/usr/bin/env python3
import sys

import tensorrt as trt


def main():
    if len(sys.argv) != 2:
        print("usage: test_onnx_tensorrt.py MODEL.onnx", file=sys.stderr)
        return 2

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    with open(sys.argv[1], "rb") as model_file:
        success = parser.parse(model_file.read())

    if not success:
        print("PARSE_FAILED errors=%d" % parser.num_errors)
        for index in range(parser.num_errors):
            print("[%d] %s" % (index, parser.get_error(index)))
        return 1

    print("PARSE_OK layers=%d inputs=%d outputs=%d" % (
        network.num_layers, network.num_inputs, network.num_outputs))
    for index in range(network.num_inputs):
        tensor = network.get_input(index)
        print("input %s shape=%s dtype=%s" % (
            tensor.name, tuple(tensor.shape), tensor.dtype))
    for index in range(network.num_outputs):
        tensor = network.get_output(index)
        print("output %s shape=%s dtype=%s" % (
            tensor.name, tuple(tensor.shape), tensor.dtype))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
