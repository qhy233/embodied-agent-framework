#!/usr/bin/env python3
"""Build a fixed-shape TensorRT engine for the robot's installed runtime."""

import argparse
import os

import tensorrt as trt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("onnx")
    parser.add_argument("engine")
    parser.add_argument("--workspace-mib", type=int, default=1024)
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    onnx_parser = trt.OnnxParser(network, logger)
    with open(args.onnx, "rb") as model_file:
        parsed = onnx_parser.parse(model_file.read())
    if not parsed:
        for index in range(onnx_parser.num_errors):
            print(onnx_parser.get_error(index))
        raise RuntimeError("TensorRT could not parse ONNX")

    config = builder.create_builder_config()
    config.max_workspace_size = args.workspace_mib * 1024 * 1024
    use_fp16 = not args.fp32 and builder.platform_has_fast_fp16
    if use_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    print("[trt-build] TensorRT=%s fp16=%s workspace=%dMiB" % (
        trt.__version__, use_fp16, args.workspace_mib), flush=True)
    print("[trt-build] input=%s output=%s" % (
        tuple(network.get_input(0).shape),
        tuple(network.get_output(0).shape)), flush=True)
    engine = builder.build_engine(network, config)
    if engine is None:
        raise RuntimeError("TensorRT engine build failed")

    temporary = args.engine + ".tmp"
    with open(temporary, "wb") as engine_file:
        engine_file.write(engine.serialize())
    os.rename(temporary, args.engine)
    print("[trt-build] wrote %s (%d bytes)" % (
        args.engine, os.path.getsize(args.engine)), flush=True)


if __name__ == "__main__":
    main()
