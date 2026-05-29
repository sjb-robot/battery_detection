from __future__ import annotations

import importlib
import pathlib
import sys
from typing import Any


SRC_ROOT = pathlib.Path(__file__).resolve().parents[2]
PROJECT_ROOT = SRC_ROOT.parent
LOCAL_MODELS_ROOT = SRC_ROOT / "models"


def _prepend_sys_path(path: pathlib.Path) -> bool:
    path = path.expanduser().resolve()
    if not path.exists():
        return False
    value = str(path)
    if value in sys.path:
        sys.path.remove(value)
    sys.path.insert(0, value)
    return True


def add_local_models_root() -> bool:
    if not LOCAL_MODELS_ROOT.exists():
        return False
    # 本地 robo_perception 既支持 `import robo_perception`，也有旧代码写成
    # `from src.models.robo_perception...`；因此需要同时暴露项目根目录、
    # src 根目录和 src/models 目录。
    _prepend_sys_path(PROJECT_ROOT)
    _prepend_sys_path(SRC_ROOT)
    _prepend_sys_path(LOCAL_MODELS_ROOT)
    return True


def add_local_package_path(path: pathlib.Path) -> bool:
    return _prepend_sys_path(path)


def prefer_official_rfdetr_source() -> bool:
    """优先使用 rf-detr-develop/src 下的官方 rfdetr 包，避免本地 wrapper 同名冲突。"""
    official_src = LOCAL_MODELS_ROOT / "rf-detr-develop" / "src"
    if not add_local_package_path(official_src):
        return False

    local_wrapper = (LOCAL_MODELS_ROOT / "rfdetr").resolve()
    for name, module in list(sys.modules.items()):
        if name != "rfdetr" and not name.startswith("rfdetr."):
            continue
        module_file = getattr(module, "__file__", None)
        if module_file and pathlib.Path(module_file).resolve().is_relative_to(local_wrapper):
            del sys.modules[name]
    return True


def resolve_local_model_arg(model_name: str | None) -> str:
    if not model_name:
        return ""

    model_path = pathlib.Path(str(model_name)).expanduser()
    if model_path.exists():
        return str(model_path)

    local_model_path = LOCAL_MODELS_ROOT / str(model_name)
    if local_model_path.exists():
        return str(local_model_path)

    return str(model_name)


def import_robo_perception_class(module_name: str, class_name: str) -> Any:
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != "robo_perception":
            raise
        if not add_local_models_root():
            raise ModuleNotFoundError(
                f"No module named 'robo_perception'; expected fallback under {LOCAL_MODELS_ROOT}"
            ) from exc
        module = importlib.import_module(module_name)

    return getattr(module, class_name)
