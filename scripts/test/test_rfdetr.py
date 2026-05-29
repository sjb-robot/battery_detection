#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from importlib import import_module
import pathlib
import sys


# scripts 目录只保留命令行入口；测试/计时核心逻辑放在 src/zaiban_detection/pipelines。
ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# 统一入口：通过 --version 或 --backend 切换 PTH / ONNX / TensorRT。
main = import_module("zaiban_detection.pipelines.rfdetr_inference").main


if __name__ == "__main__":
    main()
