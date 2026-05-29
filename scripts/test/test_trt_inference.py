#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from importlib import import_module
import pathlib
import sys


# 兼容旧入口：默认走 TensorRT detection 版本，核心逻辑仍由统一 test_rfdetr 管道执行。
ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

if "--version" not in sys.argv and "--backend" not in sys.argv:
    sys.argv[1:1] = ["--version", "trt_detection_v1"]

main = import_module("zaiban_detection.pipelines.rfdetr_inference").main


if __name__ == "__main__":
    main()
