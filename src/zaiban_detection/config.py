from __future__ import annotations

import argparse
import pathlib
from typing import Any

import yaml


def _has_option(parser: argparse.ArgumentParser, option: str) -> bool:
    return any(option in action.option_strings for action in parser._actions)


def parse_args_with_config(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """先读取 YAML 配置，再用命令行参数覆盖 YAML。"""
    config_default = None
    for action in parser._actions:
        if "--config" in action.option_strings:
            config_default = action.default
            break

    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", "--cfg", default=config_default)
    known, _ = config_parser.parse_known_args()

    if not _has_option(parser, "--config"):
        parser.add_argument("--config", "--cfg", default=None, help="YAML 配置文件路径")

    config_path = getattr(known, "config", None)
    if config_path:
        path = pathlib.Path(config_path).expanduser()
        with path.open("r", encoding="utf-8") as f:
            config_data: dict[str, Any] = yaml.safe_load(f) or {}
        if not isinstance(config_data, dict):
            raise ValueError(f"配置文件必须是 mapping: {path}")
        parser.set_defaults(**config_data)

    return parser.parse_args()
