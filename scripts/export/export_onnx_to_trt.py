#!/usr/bin/env python3
"""Convert an ONNX model to a TensorRT engine with the TensorRT Python API.

This script does not require the `trtexec` command line tool. It only requires
the TensorRT Python package and libraries to be importable in the current env.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from zaiban_detection.config import parse_args_with_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export ONNX model to TensorRT engine")
    parser.add_argument("--onnx_model", required=True, help="Path to input .onnx model")
    parser.add_argument(
        "--output_engine",
        default=None,
        help=(
            "Path to output .engine file. If a directory is provided, writes "
            "inference_model.engine inside it. Defaults to ONNX path with .engine suffix."
        ),
    )
    parser.add_argument(
        "--workspace_mb",
        type=int,
        default=4096,
        help="TensorRT workspace memory in MB",
    )
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable FP16 engine build when supported",
    )
    parser.add_argument("--verbose", action="store_true", help="Use verbose TensorRT logger")
    return parse_args_with_config(parser)


def build_engine(
    onnx_path: Path,
    engine_path: Path,
    workspace_mb: int,
    fp16: bool,
    verbose: bool,
) -> None:
    import tensorrt as trt

    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    if onnx_path.suffix.lower() != ".onnx":
        raise ValueError(f"--onnx_model must point to a .onnx file, got: {onnx_path}")
    if workspace_mb <= 0:
        raise ValueError("--workspace_mb must be > 0")
    if engine_path.exists() and engine_path.is_dir():
        engine_path = engine_path / f"{onnx_path.stem}.engine"
    elif engine_path.suffix == "":
        engine_path = engine_path / f"{onnx_path.stem}.engine"
    elif engine_path.suffix.lower() != ".engine":
        raise ValueError(f"--output_engine must be a .engine file or directory, got: {engine_path}")

    engine_path.parent.mkdir(parents=True, exist_ok=True)

    logger_level = trt.Logger.VERBOSE if verbose else trt.Logger.INFO
    logger = trt.Logger(logger_level)
    explicit_batch = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)

    with (
        trt.Builder(logger) as builder,
        builder.create_network(explicit_batch) as network,
        trt.OnnxParser(network, logger) as parser,
        builder.create_builder_config() as config,
    ):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * 1024 * 1024)

        if fp16:
            config.set_flag(trt.BuilderFlag.FP16)

        print(f"[INFO] Parsing ONNX: {onnx_path}")
        if not parser.parse(onnx_path.read_bytes()):
            print("[ERROR] Failed to parse ONNX model:")
            for idx in range(parser.num_errors):
                print(parser.get_error(idx))
            raise RuntimeError("TensorRT ONNX parser failed")

        print("[INFO] Network inputs:")
        for idx in range(network.num_inputs):
            tensor = network.get_input(idx)
            print(f"  - {tensor.name}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}")

        print("[INFO] Network outputs:")
        for idx in range(network.num_outputs):
            tensor = network.get_output(idx)
            print(f"  - {tensor.name}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}")

        print(f"[INFO] Building TensorRT engine: {engine_path}")
        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine is None:
            raise RuntimeError("TensorRT engine build failed")

        engine_path.write_bytes(serialized_engine)
        size_mb = engine_path.stat().st_size / (1024 * 1024)
        print(f"[SUCCESS] Saved TensorRT engine: {engine_path}")
        print(f"[INFO] Engine size: {size_mb:.2f} MB")


def main() -> int:
    args = parse_args()
    onnx_path = Path(args.onnx_model).expanduser().resolve()
    if args.output_engine is None:
        engine_path = onnx_path.with_suffix(".engine")
    else:
        engine_path = Path(args.output_engine).expanduser().resolve()

    build_engine(
        onnx_path=onnx_path,
        engine_path=engine_path,
        workspace_mb=args.workspace_mb,
        fp16=args.fp16,
        verbose=args.verbose,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
