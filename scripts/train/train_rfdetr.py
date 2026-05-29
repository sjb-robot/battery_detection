#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Any


os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zaiban_detection.config import parse_args_with_config  # noqa: E402
from zaiban_detection.training import BaseTrainConfig, BaseTrainer  # noqa: E402
from zaiban_detection.utils.local_models import (  # noqa: E402
    add_local_models_root,
    prefer_official_rfdetr_source,
)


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
class RFDETRTrainConfig(BaseTrainConfig):
    """RF-DETR training config loaded from YAML and CLI overrides."""

    size: str = "small"
    segmentation: bool = False
    epochs: int = 50
    batch_size: int = 4
    grad_accum_steps: int = 4
    lr: float = 5e-5
    pretrain_weights: str | None = None
    resume: str | None = None
    device: str = "cuda:0"
    resolution: int | None = None
    num_workers: int = 2
    multi_scale: bool = True
    expanded_scales: bool = True
    use_ema: bool = True


def _arg_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in {"1", "true", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"无法解析布尔值: {value}")


class RFDETRTrainer(BaseTrainer[RFDETRTrainConfig]):
    """Concrete RF-DETR training implementation for this script."""

    def validate(self) -> None:
        super().validate()
        if self.cfg.size not in {"nano", "small", "medium", "large"}:
            raise ValueError("size 只能是 nano / small / medium / large")
        if self.cfg.epochs <= 0:
            raise ValueError("epochs 必须 > 0")
        if self.cfg.batch_size <= 0:
            raise ValueError("batch_size 必须 > 0")
        if self.cfg.grad_accum_steps <= 0:
            raise ValueError("grad_accum_steps 必须 > 0")
        if self.cfg.lr <= 0:
            raise ValueError("lr 必须 > 0")
        if not self.cfg.device:
            raise ValueError("device 不能为空")
        if self.cfg.resolution is not None and self.cfg.resolution <= 0:
            raise ValueError("resolution 必须 > 0")
        if self.cfg.pretrain_weights:
            pretrain_path = Path(self.cfg.pretrain_weights).expanduser()
            if not pretrain_path.exists():
                raise FileNotFoundError(f"pretrain_weights 不存在: {pretrain_path}")

    def get_model_class(self):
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

        key = (bool(self.cfg.segmentation), self.cfg.size.lower())
        if key not in MODEL_MAP:
            available = ", ".join(sorted({k[1] for k in MODEL_MAP}))
            raise ValueError(f"不支持的模型尺寸: {self.cfg.size}; 可选: {available}")

        return class_map[MODEL_MAP[key]]

    def build_model(self):
        model_class = self.get_model_class()
        pretrain_weights = self.resolved_pretrain_weights()
        if pretrain_weights is None:
            return model_class()
        return model_class(pretrain_weights=pretrain_weights)

    def resolved_pretrain_weights(self) -> str | None:
        if not self.cfg.pretrain_weights:
            return None
        return str(Path(self.cfg.pretrain_weights).expanduser().resolve())

    def run(self) -> None:
        self.validate()

        pretrain_weights = self.resolved_pretrain_weights()
        if pretrain_weights is None:
            print("[INFO] Initial weights: official RF-DETR default pretrained weights")
        else:
            print(f"[INFO] Initial weights: {pretrain_weights}")

        print(f"[INFO] dataset_dir: {self.dataset_dir}")
        print(f"[INFO] output_dir: {self.output_dir}")
        print(f"[INFO] task: {'segmentation' if self.cfg.segmentation else 'detection'}")
        print(f"[INFO] size: {self.cfg.size}")
        print(f"[INFO] device: {self.cfg.device}")
        print(f"[INFO] batch_size: {self.cfg.batch_size}, grad_accum_steps: {self.cfg.grad_accum_steps}")

        train_kwargs = dict(
            dataset_dir=str(self.dataset_dir),
            output_dir=str(self.output_dir),
            epochs=self.cfg.epochs,
            batch_size=self.cfg.batch_size,
            grad_accum_steps=self.cfg.grad_accum_steps,
            lr=self.cfg.lr,
            resume=self.cfg.resume,
            device=self.cfg.device,
            num_workers=self.cfg.num_workers,
            multi_scale=self.cfg.multi_scale,
            expanded_scales=self.cfg.expanded_scales,
            use_ema=self.cfg.use_ema,
        )
        if self.cfg.resolution is not None:
            train_kwargs["resolution"] = self.cfg.resolution

        model = self.build_model()
        model.train(**train_kwargs)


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
    parser.add_argument("--device", default=None, help="训练设备，例如 cuda:0 / cpu")
    parser.add_argument("--resolution", type=int, default=None, help="覆盖模型训练分辨率")
    parser.add_argument("--num_workers", type=int, default=None, help="DataLoader worker 数")
    parser.add_argument("--multi_scale", type=_arg_bool, nargs="?", const=True, default=None, help="是否启用多尺度训练")
    parser.add_argument("--expanded_scales", type=_arg_bool, nargs="?", const=True, default=None, help="是否启用扩展尺度")
    parser.add_argument("--use_ema", type=_arg_bool, nargs="?", const=True, default=None, help="是否启用 EMA")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parse_args_with_config(parser)
    cfg_data = {key: value for key, value in vars(args).items() if key != "config"}
    cfg = RFDETRTrainConfig(**cfg_data)
    trainer = RFDETRTrainer(cfg)
    trainer.run()


if __name__ == "__main__":
    main()
