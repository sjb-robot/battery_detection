#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export RF-DETR model from PTH checkpoint to ONNX format for inference acceleration.

Usage:
    python export_to_onnx.py --checkpoint <path/to/model.pth> --output_dir <export_dir> --shape 640 640
"""


import argparse
import sys
from pathlib import Path
from typing import Any

import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from zaiban_detection.config import parse_args_with_config  # noqa: E402

from rfdetr import (
    RFDETRLarge,
    RFDETRMedium,
    RFDETRNano,
    RFDETRSegLarge,
    RFDETRSegMedium,
    RFDETRSegNano,
    RFDETRSegSmall,
    RFDETRSmall,
)


def get_model_class(task: str, size: str):
    """Return RF-DETR model class by task type and size."""
    task = task.lower()
    size = size.lower()
    model_map = {
        ("detection", "nano"): RFDETRNano,
        ("detection", "small"): RFDETRSmall,
        ("detection", "medium"): RFDETRMedium,
        ("detection", "large"): RFDETRLarge,
        ("segmentation", "nano"): RFDETRSegNano,
        ("segmentation", "small"): RFDETRSegSmall,
        ("segmentation", "medium"): RFDETRSegMedium,
        ("segmentation", "large"): RFDETRSegLarge,
    }
    key = (task, size)
    if key not in model_map:
        raise ValueError("Unsupported task/size combination. Choose task from detection/segmentation and size from nano/small/medium/large.")
    return model_map[key]


def get_model_divisor(model_class) -> int:
    """Infer required input shape divisor from model config.

    Typical values are 24 or 32, used to validate --shape alignment.
    """
    config_cls = getattr(model_class, "_model_config_class", None)
    if config_cls is None:
        return 24

    patch_size = getattr(config_cls, "model_fields", {}).get("patch_size")
    num_windows = getattr(config_cls, "model_fields", {}).get("num_windows")

    patch_size_default = getattr(patch_size, "default", None)
    num_windows_default = getattr(num_windows, "default", None)

    if isinstance(patch_size_default, int) and isinstance(num_windows_default, int):
        return patch_size_default * num_windows_default

    return 24


def main():
    """CLI entrypoint for exporting a trained RF-DETR checkpoint to ONNX."""
    parser = argparse.ArgumentParser(description="Export RF-DETR checkpoint to ONNX format")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained PTH checkpoint",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="onnx_exports",
        help="Output directory for ONNX model (default: onnx_exports)",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="segmentation",
        choices=["detection", "segmentation"],
        help="Model task type (default: segmentation)",
    )
    parser.add_argument(
        "--size",
        type=str,
        default="small",
        choices=["nano", "small", "medium", "large"],
        help="Model size (default: small)",
    )
    parser.add_argument(
        "--detection-only",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--shape",
        type=int,
        nargs=2,
        default=None,
        help="Input shape (H W). If omitted, uses model default resolution.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size (default: 1)",
    )
    parser.add_argument(
        "--opset_version",
        type=int,
        default=17,
        help="ONNX opset version (default: 17)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print verbose export information",
    )
    parser.add_argument(
        "--allow_bicubic_antialias",
        action="store_true",
        help=(
            "Keep bicubic antialias=True during export. By default, export script turns it off "
            "to avoid ONNX unsupported operator aten::_upsample_bicubic2d_aa."
        ),
    )

    args = parse_args_with_config(parser)

    # 先检查 checkpoint 是否存在，避免后面白跑。
    # Validate checkpoint
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"[ERROR] Checkpoint not found: {checkpoint_path}")
        return 1

    if args.detection_only:
        args.task = "detection"

    model_class = get_model_class(args.task, args.size)
    divisor = get_model_divisor(model_class)

    # 只有显式给了 --shape 才做尺寸合法性校验；否则交给模型默认分辨率。
    # Validate shape only when caller explicitly provides one.
    if args.shape is not None:
        if args.shape[0] % divisor != 0 or args.shape[1] % divisor != 0:
            valid_shapes = [s for s in range(divisor * 8, 801, divisor)]
            print(f"[ERROR] Shape {args.shape} not divisible by {divisor}.")
            print(f"[INFO] Valid resolutions ({divisor}-aligned): {valid_shapes}")
            if divisor == 32:
                print("[INFO] Recommended: 384, 416, 448, 512, 576, 640")
            elif divisor == 24:
                print("[INFO] Recommended: 384, 432, 480, 576, 672")
            else:
                print(f"[INFO] Recommended: use multiples of {divisor}")
            return 1

    # 创建 ONNX 导出目录。
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading model checkpoint: {checkpoint_path}")
    # 从 PTH checkpoint 恢复模型权重。
    model = model_class(pretrain_weights=str(checkpoint_path))

    print(f"[INFO] Exporting {args.size} {args.task} model to ONNX...")
    print(f"       Output directory: {output_dir}")
    if args.shape is None:
        print("       Input shape: model default")
    else:
        print(f"       Input shape: {args.shape[0]}x{args.shape[1]}")
    print(f"       Batch size: {args.batch_size}")
    print(f"       Opset version: {args.opset_version}")

    # 为了兼容 ONNX，默认会临时关闭 bicubic + antialias=True 这一组合。
    original_interpolate = None
    if not args.allow_bicubic_antialias:
        original_interpolate = F.interpolate

        # 这是一个运行时 monkey patch：只在导出期间改写 F.interpolate。
        def _onnx_safe_interpolate(*f_args: Any, **f_kwargs: Any):
            mode = f_kwargs.get("mode")
            antialias = f_kwargs.get("antialias", False)
            if mode == "bicubic" and antialias:
                f_kwargs["antialias"] = False
            return original_interpolate(*f_args, **f_kwargs)

        F.interpolate = _onnx_safe_interpolate
        print("[INFO] ONNX export compatibility: force bicubic antialias=False")

    # 真正执行模型导出。
    try:
        # output_dir 里通常会生成 inference_model.onnx 以及相关辅助文件。
        model.export(
            output_dir=str(output_dir),
            shape=tuple(args.shape) if args.shape is not None else None,
            batch_size=args.batch_size,
            opset_version=args.opset_version,
            verbose=args.verbose,
        )
        print(f"[SUCCESS] Model exported successfully!")
        onnx_path = output_dir / "inference_model.onnx"
        if onnx_path.exists():
            file_size_mb = onnx_path.stat().st_size / (1024 * 1024)
            print(f"[INFO] ONNX model size: {file_size_mb:.2f} MB")
            print(f"[INFO] Export path: {onnx_path}")
        return 0
    # 导出失败时打印完整堆栈，便于定位算子或尺寸问题。
    except Exception as e:
        print(f"[ERROR] Export failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    # 无论成功失败，都把 F.interpolate 恢复，避免污染进程中的其他逻辑。
    finally:
        if original_interpolate is not None:
            F.interpolate = original_interpolate


if __name__ == "__main__":
    exit(main())
