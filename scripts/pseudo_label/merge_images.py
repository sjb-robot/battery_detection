#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""图片合并入口脚本。

把多个来源目录里的图片汇总到一个目录，并按序号重新命名，方便后续统一训练或伪标注。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from zaiban_detection.config import parse_args_with_config  # noqa: E402


DEFAULT_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="合并多个图片目录，并按序号重命名。"
    )
    parser.add_argument(
        "src_dirs",
        nargs="*",
        type=Path,
        help="要合并的源图片目录，可以传多个。",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="合并后的输出目录。",
    )
    parser.add_argument(
        "--prefix",
        default="",
        help="可选文件名前缀，例如 image_ 会生成 image_000000.jpg。",
    )
    parser.add_argument(
        "--digits",
        default=6,
        type=int,
        help="序号位数，默认 6 位。",
    )
    parser.add_argument(
        "--start",
        default=0,
        type=int,
        help="输出序号起点，默认 0。",
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=list(DEFAULT_EXTENSIONS),
        help="要纳入合并的图片后缀，默认 .jpg .jpeg .png .bmp .webp。",
    )
    parser.add_argument(
        "--non-recursive",
        action="store_true",
        help="只扫描源目录第一层，不递归子目录。",
    )
    return parse_args_with_config(parser)


def normalize_extensions(extensions: list[str]) -> set[str]:
    return {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions}


def collect_images(src_dirs: list[Path], extensions: set[str], recursive: bool) -> list[Path]:
    images: list[Path] = []

    for src_dir in src_dirs:
        if not src_dir.exists():
            raise FileNotFoundError(f"Source folder does not exist: {src_dir}")
        if not src_dir.is_dir():
            raise NotADirectoryError(f"Source path is not a folder: {src_dir}")

        iterator = src_dir.rglob("*") if recursive else src_dir.glob("*")
        images.extend(p for p in iterator if p.is_file() and p.suffix.lower() in extensions)

    return sorted(images, key=lambda p: str(p.resolve()))


def ensure_clean_output_dir(output_dir: Path, extensions: set[str]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_images = [
        p for p in output_dir.iterdir() if p.is_file() and p.suffix.lower() in extensions
    ]
    if existing_images:
        raise FileExistsError(
            f"Output folder already contains {len(existing_images)} image file(s): {output_dir}"
        )


def copy_with_sequential_names(
    images: list[Path],
    output_dir: Path,
    prefix: str,
    digits: int,
    start: int,
) -> None:
    for offset, image_path in enumerate(images):
        index = start + offset
        new_name = f"{prefix}{index:0{digits}d}{image_path.suffix.lower()}"
        new_path = output_dir / new_name
        shutil.copy2(image_path, new_path)


def main() -> None:
    args = parse_args()
    src_dirs = [Path(src_dir) for src_dir in args.src_dirs]
    output = Path(args.output) if args.output else None

    if not args.src_dirs:
        raise SystemExit("No source folders provided. Use positional folders or set src_dirs in YAML.")
    if output is None:
        raise SystemExit("No output folder provided. Use --output or set output in YAML.")

    extensions = normalize_extensions(args.extensions)
    images = collect_images(src_dirs, extensions, recursive=not args.non_recursive)

    if not images:
        raise SystemExit("No images found in the source folders.")

    ensure_clean_output_dir(output, extensions)
    copy_with_sequential_names(
        images=images,
        output_dir=output,
        prefix=args.prefix,
        digits=args.digits,
        start=args.start,
    )

    print(f"Merged {len(images)} image(s) into: {output}")
    print(f"First file: {args.prefix}{args.start:0{args.digits}d}{images[0].suffix.lower()}")
    last_index = args.start + len(images) - 1
    print(f"Last file : {args.prefix}{last_index:0{args.digits}d}{images[-1].suffix.lower()}")


if __name__ == "__main__":
    main()
