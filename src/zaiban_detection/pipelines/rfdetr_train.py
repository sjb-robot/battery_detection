"""Deprecated RF-DETR training pipeline module.

Shared training abstractions live in :mod:`zaiban_detection.training`.
The concrete RF-DETR training implementation lives in
``scripts/train/train_rfdetr.py``.
"""


def main() -> None:
    raise SystemExit(
        "RF-DETR 训练实现已移动到 scripts/train/train_rfdetr.py；"
        "请运行: python scripts/train/train_rfdetr.py --config <config.yaml>"
    )
