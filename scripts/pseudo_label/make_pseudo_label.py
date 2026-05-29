#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from importlib import import_module
import pathlib
import sys


# 入口脚本只负责把项目的 `src/` 加入搜索路径，然后转发到包内的统一伪标注管道。
# 这样核心逻辑就不会留在 scripts/ 里。
ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# 真正的调度逻辑放在 `zaiban_detection.pipelines.pseudo_label`。
main = import_module("zaiban_detection.pipelines.pseudo_label").main


if __name__ == "__main__":
    main()
