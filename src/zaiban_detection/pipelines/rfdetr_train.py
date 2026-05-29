from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from zaiban_detection.config import parse_args_with_config
from zaiban_detection.utils.local_models import add_local_models_root, prefer_official_rfdetr_source


MODEL_MAP = {
    (False, "nano"): "RFDETRNano",
    (False, "small"): "RFDETRSmall",
    (False, "medium"): "RFDETRMedium",
    (False, "large"): "RFDETRLarge",
    (True, "nano"): "RFDETRSegNano",
    (True, "small"): "RFDETRSegSmall",
    (True, "medium"): "RFDETRSegMedium",
    (True, "large"): "RFDETRSegLarge",
}


@dataclass
class RFDETRTrainConfig:
    """RF-DETR 训练配置。"""

    dataset_dir: str
    output_dir: str
    size: str = "small"
    segmentation: bool = False
    epochs: int = 50
    batch_size: int = 4
    grad_accum_steps: int = 4
    lr: float = 5e-5
    pretrain_weights: str | None = None
    resume: str | None = None


def _arg_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in {"1", "true", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"无法解析布尔值: {value}")


def get_model_class(segmentation: bool, size: str):
    """根据任务类型和模型尺寸选择 RF-DETR 类。"""
    add_local_models_root()
    prefer_official_rfdetr_source()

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

    class_map = {
        "RFDETRNano": RFDETRNano,
        "RFDETRSmall": RFDETRSmall,
        "RFDETRMedium": RFDETRMedium,
        "RFDETRLarge": RFDETRLarge,
        "RFDETRSegNano": RFDETRSegNano,
        "RFDETRSegSmall": RFDETRSegSmall,
        "RFDETRSegMedium": RFDETRSegMedium,
        "RFDETRSegLarge": RFDETRSegLarge,
    }

    key = (bool(segmentation), size.lower())
    if key not in MODEL_MAP:
        available = ", ".join(sorted({k[1] for k in MODEL_MAP}))
        raise ValueError(f"不支持的模型尺寸: {size}; 可选: {available}")

    return class_map[MODEL_MAP[key]]


def build_model(segmentation: bool, size: str, pretrain_weights: str | None = None):
    """实例化 RF-DETR 训练模型。"""
    model_class = get_model_class(segmentation, size)
    if pretrain_weights is None:
        return model_class()
    return model_class(pretrain_weights=pretrain_weights)


def validate_config(cfg: RFDETRTrainConfig) -> None:
    """训练前做轻量配置校验。"""
    if cfg.size not in {"nano", "small", "medium", "large"}:
        raise ValueError("size 只能是 nano / small / medium / large")
    if cfg.epochs <= 0:
        raise ValueError("epochs 必须 > 0")
    if cfg.batch_size <= 0:
        raise ValueError("batch_size 必须 > 0")
    if cfg.grad_accum_steps <= 0:
        raise ValueError("grad_accum_steps 必须 > 0")
    if cfg.lr <= 0:
        raise ValueError("lr 必须 > 0")
    if not cfg.dataset_dir:
        raise ValueError("dataset_dir 不能为空")
    if not cfg.output_dir:
        raise ValueError("output_dir 不能为空")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RF-DETR 训练入口")
    parser.add_argument("--config", "--cfg", default="configs/train/train_rfdetr_segmentation.yaml", help="YAML 配置文件")
    parser.add_argument("--dataset_dir", default=None, help="COCO split 数据集根目录")
    parser.add_argument("--output_dir", default=None, help="训练输出目录")
    parser.add_argument("--size", choices=["nano", "small", "medium", "large"], default=None, help="模型尺寸")
    parser.add_argument("--segmentation", type=_arg_bool, nargs="?", const=True, default=None, help="是否训练实例分割模型")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=None, help="batch size")
    parser.add_argument("--grad_accum_steps", type=int, default=None, help="梯度累积步数")
    parser.add_argument("--lr", type=float, default=None, help="学习率")
    parser.add_argument("--pretrain_weights", default=None, help="可选预训练权重路径")
    parser.add_argument("--resume", default=None, help="断点续训 checkpoint 路径")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parse_args_with_config(parser)
    cfg_data = {key: value for key, value in vars(args).items() if key != "config"}
    cfg = RFDETRTrainConfig(**cfg_data)
    validate_config(cfg)

    dataset_dir = Path(cfg.dataset_dir).expanduser()
    if not dataset_dir.exists():
        raise FileNotFoundError(f"dataset_dir 不存在: {dataset_dir}")

    pretrain_weights = None
    if cfg.pretrain_weights:
        pretrain_path = Path(cfg.pretrain_weights).expanduser()
        if not pretrain_path.exists():
            raise FileNotFoundError(f"pretrain_weights 不存在: {pretrain_path}")
        pretrain_weights = str(pretrain_path.resolve())

    if pretrain_weights is None:
        print("[INFO] Initial weights: official RF-DETR default pretrained weights")
    else:
        print(f"[INFO] Initial weights: {pretrain_weights}")

    print(f"[INFO] dataset_dir: {dataset_dir}")
    print(f"[INFO] output_dir: {cfg.output_dir}")
    print(f"[INFO] task: {'segmentation' if cfg.segmentation else 'detection'}")
    print(f"[INFO] size: {cfg.size}")

    model = build_model(cfg.segmentation, cfg.size, pretrain_weights=pretrain_weights)
    model.train(
        dataset_dir=str(dataset_dir),
        output_dir=str(Path(cfg.output_dir).expanduser()),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        grad_accum_steps=cfg.grad_accum_steps,
        lr=cfg.lr,
        resume=cfg.resume,
    )
