#!/usr/bin/env python3
"""Run one zero-image inference without requiring PyCUDA."""

import argparse
import ctypes
import time

import numpy as np
import tensorrt as trt


CUDA_SUCCESS = 0
CUDA_MEMCPY_HOST_TO_DEVICE = 1
CUDA_MEMCPY_DEVICE_TO_HOST = 2


def cuda_check(code, operation):
    if code != CUDA_SUCCESS:
        raise RuntimeError("%s failed with CUDA error %d" % (operation, code))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine")
    args = parser.parse_args()

    cuda = ctypes.CDLL("libcudart.so")
    cuda.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    cuda.cudaMemcpy.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    cuda.cudaFree.argtypes = [ctypes.c_void_p]
    logger = trt.Logger(trt.Logger.WARNING)

    with open(args.engine, "rb") as engine_file:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(engine_file.read())
    if engine is None:
        raise RuntimeError("could not deserialize TensorRT engine")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("could not create TensorRT execution context")

    input_index = engine.get_binding_index("images")
    output_index = engine.get_binding_index("output0")
    input_shape = tuple(context.get_binding_shape(input_index))
    output_shape = tuple(context.get_binding_shape(output_index))
    input_array = np.zeros(input_shape, dtype=np.float32)
    output_array = np.empty(output_shape, dtype=np.float32)

    input_device = ctypes.c_void_p()
    output_device = ctypes.c_void_p()
    cuda_check(cuda.cudaMalloc(
        ctypes.byref(input_device), input_array.nbytes), "cudaMalloc(input)")
    cuda_check(cuda.cudaMalloc(
        ctypes.byref(output_device), output_array.nbytes), "cudaMalloc(output)")
    try:
        cuda_check(cuda.cudaMemcpy(
            input_device, ctypes.c_void_p(input_array.ctypes.data),
            input_array.nbytes, CUDA_MEMCPY_HOST_TO_DEVICE), "input copy")
        bindings = [0] * engine.num_bindings
        bindings[input_index] = input_device.value
        bindings[output_index] = output_device.value
        start = time.monotonic()
        if not context.execute_v2(bindings):
            raise RuntimeError("TensorRT execute_v2 returned false")
        elapsed = time.monotonic() - start
        cuda_check(cuda.cudaMemcpy(
            ctypes.c_void_p(output_array.ctypes.data), output_device,
            output_array.nbytes, CUDA_MEMCPY_DEVICE_TO_HOST), "output copy")
    finally:
        cuda.cudaFree(input_device)
        cuda.cudaFree(output_device)

    print("INFERENCE_OK input=%s output=%s time=%.3fs finite=%s range=[%.6f,%.6f]" % (
        input_shape, output_shape, elapsed,
        bool(np.isfinite(output_array).all()),
        float(output_array.min()), float(output_array.max())))


if __name__ == "__main__":
    main()
