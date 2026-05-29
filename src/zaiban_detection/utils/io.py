from __future__ import annotations

import hashlib
import pathlib
import shutil


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def str2bool(v: str | bool) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in {"1", "true", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"无法解析布尔值: {v}")


def ensure_dir(path: pathlib.Path) -> pathlib.Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_images(input_path: str) -> list[pathlib.Path]:
    """读取单张图片或目录下第一层图片。"""
    p = pathlib.Path(input_path).expanduser()
    if p.is_file():
        return [p.resolve()]
    if not p.exists():
        raise FileNotFoundError(f"输入路径不存在: {p}")
    return sorted(x.resolve() for x in p.iterdir() if x.is_file() and x.suffix.lower() in IMAGE_EXTENSIONS)


def collect_input_images(input_path: str | pathlib.Path, recursive: bool = True) -> list[pathlib.Path]:
    """推理测试用图片收集函数，支持单图、目录和 txt 清单。"""
    p = pathlib.Path(input_path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"输入路径不存在: {p}")

    if p.is_dir():
        iterator = p.rglob("*") if recursive else p.glob("*")
        return sorted(x.resolve() for x in iterator if x.is_file() and x.suffix.lower() in IMAGE_EXTENSIONS)

    if p.suffix.lower() in IMAGE_EXTENSIONS:
        return [p.resolve()]

    if p.suffix.lower() == ".txt":
        images: list[pathlib.Path] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            value = line.strip()
            if not value or value.startswith("#"):
                continue
            candidate = pathlib.Path(value).expanduser()
            if candidate.exists() and candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS:
                images.append(candidate.resolve())
        return images

    raise ValueError(f"不支持的输入路径类型: {p}")


def load_image_bgr(image_path: str | pathlib.Path):
    """使用 OpenCV 读取 BGR 图片；延迟导入 cv2，避免 --help 依赖推理环境。"""
    import cv2

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"无法读取图片: {image_path}")
    return image


def resolve_output_file(path_value: str | pathlib.Path, default_name: str) -> pathlib.Path:
    """把用户传入的输出路径解析成具体文件路径。"""
    path = pathlib.Path(path_value).expanduser()
    if path.exists() and path.is_dir():
        return path / default_name
    if path.suffix:
        return path
    return path / default_name


def resolve_output_image_path(base_path: str | pathlib.Path, source_image: pathlib.Path, multiple: bool) -> pathlib.Path:
    """多图推理时，为每张输入图生成稳定的可视化输出路径。"""
    if not multiple:
        return resolve_output_file(base_path, "rfdetr_prediction.png")

    base = pathlib.Path(base_path).expanduser()
    root = base.parent / base.stem if base.suffix else base
    return root / f"{source_image.stem}_prediction.png"


def make_unique_stem(img_path: pathlib.Path) -> str:
    """避免不同目录下同名图片输出相互覆盖。"""
    parent_part = img_path.parent.as_posix()
    digest = hashlib.md5(parent_part.encode("utf-8")).hexdigest()[:8]
    return f"{img_path.stem}_{digest}"


def clean_output_dir(output_dir: pathlib.Path, ls_image_subdir: str = "ls_images") -> None:
    """清理旧输出，避免重复运行时旧结果残留。"""
    if not output_dir.exists():
        return
    for name in ["preview", "masks", "crops", ls_image_subdir]:
        p = output_dir / name
        if p.exists() and p.is_dir():
            shutil.rmtree(p)
    for name in ["labelstudio.json", "coco.json"]:
        p = output_dir / name
        if p.exists() and p.is_file():
            p.unlink()


def ensure_input_output_safe(input_path: pathlib.Path, output_dir: pathlib.Path) -> None:
    """防止输出目录嵌套在输入目录内，导致输出图又被当成输入。"""
    input_path = input_path.resolve()
    output_dir = output_dir.resolve()
    input_dir = input_path.parent if input_path.is_file() else input_path

    try:
        output_dir.relative_to(input_dir)
        raise ValueError(f"输出目录 {output_dir} 位于输入目录 {input_dir} 内部，可能导致输出文件被再次读取。")
    except ValueError as exc:
        if "位于输入目录" in str(exc):
            raise

    try:
        input_dir.relative_to(output_dir)
        raise ValueError(f"输入目录 {input_dir} 位于输出目录 {output_dir} 内部，这是不允许的。")
    except ValueError as exc:
        if "位于输出目录" in str(exc):
            raise
