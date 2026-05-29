#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SAM3 实例检测分割脚本

功能：
1. 直接使用 SAM3 的文本提示能力检测并分割目标实例；
2. 不再先调用 Qwen 做 bbox 检测；
3. 保存每个实例的二值 mask、可视化预览图和 JSON 元数据；
4. 输出结构：
   - masks/*.png              每个实例一张二值 mask
   - preview/*.jpg            每张图的总览叠加图
   - crops/*.jpg              可选：每个实例 bbox 对应的裁剪图
   - results.json             全局结果汇总

运行：
    python test/qwen_sam3_instance_seg.py --config config/qwen_sam3.yaml

支持命令行覆盖：
    python test/qwen_sam3_instance_seg.py --config config/qwen_sam3.yaml \\
        --text-prompt "white ellipse object" \\
        --input data/rgb/
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import pathlib
import shutil
import sys
from dataclasses import asdict, dataclass
from typing import Any, Iterable

import cv2
import numpy as np
import torch
import yaml
from PIL import Image


# =========================================================
# 配置
# =========================================================

@dataclass
class SAM3InstanceConfig:
    # 输入 / 输出
    input: str = ""
    output: str = "output/sam3_results"
    clean_output: bool = True
    save_preview: bool = True
    save_crops: bool = True
    save_json: bool = True

    # SAM3 模型配置
    # sam3_model: Hugging Face 模型目录或模型名，例如 models/sam3 / facebook/sam3
    sam3_model: str = "models/sam3"
    # sam3_backend: transformers 适合直接加载 models/sam3 这种 Hugging Face 模型目录
    sam3_backend: str = "transformers"  # auto / transformers / official
    # sam3_repo_dir: 官方 sam3 代码仓库路径；使用 transformers 后端时可留空
    sam3_repo_dir: str = ""
    # sam3_checkpoint: 官方 sam3 后端使用的 checkpoint；transformers 后端通常不需要
    sam3_checkpoint: str = ""
    sam3_device: str = "cuda:0"
    sam3_autocast_dtype: str = "bfloat16"  # official 后端推荐使用 bfloat16 autocast；可选 bfloat16 / float16 / float32 / none
    sam3_text_prompt: str = "object"
    sam3_score_threshold: float = 0.5
    sam3_mask_threshold: float = 0.2

    # 后处理
    restrict_mask_to_bbox: bool = False
    bbox_padding: int = 0
    min_box_size: int = 2
    max_box_size: int = 0
    min_mask_area: int = 20
    max_mask_area: int = 0
    open_ksize: int = 0
    close_ksize: int = 0

    # 误检过滤：要求候选目标周围背景足够暗，用于排除白桌面上的圆形物体。
    dark_context_filter: bool = False
    dark_context_padding: int = 12
    dark_context_max_mean: float = 120.0
    dark_context_min_ratio: float = 0.45

    # 输出
    class_name: str = "object"


def load_config(path: str | pathlib.Path) -> SAM3InstanceConfig:
    """从 YAML 文件加载配置，并兼容旧的 qwen_sam3 顶层名称。"""
    cfg_path = pathlib.Path(path).expanduser()
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    # 兼容旧配置的顶层 key，避免用户现有命令需要改。
    if "qwen_sam3" in data and isinstance(data["qwen_sam3"], dict):
        data = data["qwen_sam3"]
    elif "sam3_instance_seg" in data and isinstance(data["sam3_instance_seg"], dict):
        data = data["sam3_instance_seg"]

    data = dict(data)

    # 兼容旧字段：detect_query 现在就是 SAM3 的文本提示。
    if data.get("detect_query") and not data.get("sam3_text_prompt"):
        data["sam3_text_prompt"] = data["detect_query"]

    # 旧版 Qwen 字段已经不再使用，静默丢弃，方便旧 YAML 逐步迁移。
    ignored_old_keys = {"qwen_model", "qwen_max_new_tokens", "detect_query", "sam3_use_box_prompt", "sam3_select_strategy"}
    for key in ignored_old_keys:
        data.pop(key, None)

    valid_keys = set(SAM3InstanceConfig.__dataclass_fields__.keys())
    unknown = sorted(set(data.keys()) - valid_keys)
    if unknown:
        raise ValueError(f"config 中存在未知字段: {unknown}")

    return SAM3InstanceConfig(**data)


# =========================================================
# 通用工具函数
# =========================================================

def ensure_dir(path: pathlib.Path) -> pathlib.Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_images(input_path: str) -> list[pathlib.Path]:
    """从单张图片或图片文件夹中收集输入图片。"""
    p = pathlib.Path(input_path).expanduser()
    if p.is_file():
        return [p.resolve()]

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(x.resolve() for x in p.iterdir() if x.is_file() and x.suffix.lower() in exts)


def make_unique_stem(img_path: pathlib.Path) -> str:
    """为图片生成稳定且不易重名的输出前缀。"""
    digest = hashlib.md5(img_path.parent.as_posix().encode("utf-8")).hexdigest()[:8]
    return f"{img_path.stem}_{digest}"


def clip_bbox_xyxy(bbox: Iterable[float], w: int, h: int) -> list[float]:
    """裁剪 bbox 到图像范围内，格式为 [x1, y1, x2, y2]。"""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    x1 = max(0.0, min(float(w - 1), x1))
    y1 = max(0.0, min(float(h - 1), y1))
    x2 = max(0.0, min(float(w - 1), x2))
    y2 = max(0.0, min(float(h - 1), y2))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def pad_bbox_xyxy(bbox: Iterable[float], pad: int, w: int, h: int) -> list[float]:
    """按像素扩展 bbox,并裁剪到图像范围。"""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return clip_bbox_xyxy([x1 - pad, y1 - pad, x2 + pad, y2 + pad], w, h)


def bbox_mask(h: int, w: int, bbox_xyxy: Iterable[float]) -> np.ndarray:
    """根据 bbox 生成二值区域，用于可选的 mask 限制。"""
    x1, y1, x2, y2 = clip_bbox_xyxy(bbox_xyxy, w, h)
    m = np.zeros((h, w), dtype=np.uint8)
    x1i, y1i = int(np.floor(x1)), int(np.floor(y1))
    x2i, y2i = int(np.ceil(x2)), int(np.ceil(y2))
    if x2i > x1i and y2i > y1i:
        m[y1i:y2i, x1i:x2i] = 255
    return m


def mask_to_bbox_xyxy(mask: np.ndarray, w: int, h: int) -> list[float]:
    """当模型没有返回 bbox 时，从 mask 反算一个 bbox。"""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return clip_bbox_xyxy([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], w, h)


def restrict_to_bbox(mask: np.ndarray, bbox_xyxy: Iterable[float]) -> np.ndarray:
    """可选：将掩码限制在 bbox 内，默认关闭，因为 SAM3 已直接输出实例 mask。"""
    h, w = mask.shape[:2]
    keep = bbox_mask(h, w, bbox_xyxy)
    return ((mask > 0) & (keep > 0)).astype(np.uint8) * 255


def postprocess_mask(mask: np.ndarray, cfg: SAM3InstanceConfig, bbox_xyxy: list[float] | None = None) -> np.ndarray:
    """对 SAM3 输出的 mask 做轻量后处理：去噪、填孔、可选 bbox 限制。"""
    m = (mask > 0).astype(np.uint8) * 255

    if cfg.open_ksize and cfg.open_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.open_ksize, cfg.open_ksize))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)

    if cfg.close_ksize and cfg.close_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.close_ksize, cfg.close_ksize))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)

    if cfg.restrict_mask_to_bbox and bbox_xyxy is not None:
        m = restrict_to_bbox(m, bbox_xyxy)

    return m


def mask_area(mask: np.ndarray) -> int:
    """计算 mask 面积，单位为像素。"""
    return int((mask > 0).sum())


def bbox_context_stats(img_bgr: np.ndarray, bbox_xyxy: list[float], padding: int) -> dict[str, float]:
    """统计 bbox 外圈背景亮度，用于判断目标是否位于黑色物料表面。"""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in clip_bbox_xyxy(bbox_xyxy, w, h)]
    rx1, ry1, rx2, ry2 = [int(round(v)) for v in pad_bbox_xyxy(bbox_xyxy, padding, w, h)]

    ring = np.zeros((h, w), dtype=np.uint8)
    ring[ry1:ry2, rx1:rx2] = 1
    ring[y1:y2, x1:x2] = 0

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    values = gray[ring > 0]
    if values.size == 0:
        return {"mean": 255.0, "dark_ratio": 0.0}

    return {
        "mean": float(values.mean()),
        "dark_ratio": float((values < 100).mean()),
    }


def passes_candidate_filters(
    img_bgr: np.ndarray,
    bbox_xyxy: list[float],
    area: int,
    cfg: SAM3InstanceConfig,
) -> tuple[bool, str, dict[str, float]]:
    """根据几何尺寸和周围背景过滤 SAM3 候选。"""
    x1, y1, x2, y2 = bbox_xyxy
    bw, bh = x2 - x1, y2 - y1
    stats: dict[str, float] = {}

    if cfg.max_box_size and (bw > cfg.max_box_size or bh > cfg.max_box_size):
        return False, f"bbox 过大: {bw:.1f}x{bh:.1f}", stats

    if cfg.max_mask_area and area > cfg.max_mask_area:
        return False, f"mask 面积过大: {area}", stats

    if cfg.dark_context_filter:
        stats = bbox_context_stats(img_bgr, bbox_xyxy, cfg.dark_context_padding)
        if stats["mean"] > cfg.dark_context_max_mean:
            return False, f"周围背景过亮: mean={stats['mean']:.1f}", stats
        if stats["dark_ratio"] < cfg.dark_context_min_ratio:
            return False, f"周围黑色比例过低: dark_ratio={stats['dark_ratio']:.2f}", stats

    return True, "", stats


def draw_overlay(img_bgr: np.ndarray, mask: np.ndarray, bbox_xyxy: list[float], text: str) -> np.ndarray:
    """在预览图上叠加 mask、bbox 和实例标签。"""
    vis = img_bgr.copy()
    mb = mask > 0
    overlay = vis.copy()
    overlay[mb] = (0, 0, 255)
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)

    x1, y1, x2, y2 = map(int, bbox_xyxy)
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(
        vis,
        text,
        (max(0, x1), max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return vis


def to_numpy(value: Any) -> np.ndarray | None:
    """把 torch.Tensor/list/numpy 统一转成 numpy，便于后续处理。"""
    if value is None:
        return None
    if torch.is_tensor(value):
        tensor = value.detach()
        # numpy 不能直接接收 torch.bfloat16；autocast 推理输出先转 float32。
        if tensor.dtype in {torch.bfloat16, torch.float16}:
            tensor = tensor.float()
        return tensor.cpu().numpy()
    return np.asarray(value)


# =========================================================
# SAM3 检测分割器
# =========================================================

class SAM3InstanceSegmenter:
    """
    SAM3 实例检测分割器。

    根据 models/sam3/README.md，SAM3 可以用文本提示直接返回所有匹配实例的：
    - masks: 实例分割结果
    - boxes: 实例检测框，xyxy 像素坐标
    - scores: 置信度
    """

    def __init__(self, cfg: SAM3InstanceConfig):
        self.cfg = cfg
        self.device = self._resolve_device(cfg.sam3_device)
        self.backend = ""
        self.model = None
        self.processor = None
        self.autocast_dtype = self._resolve_autocast_dtype(cfg.sam3_autocast_dtype)

        backend = cfg.sam3_backend.lower()
        if backend not in {"auto", "transformers", "official"}:
            raise ValueError("sam3_backend 只能是 auto / transformers / official")

        errors: list[str] = []

        # 官方 sam3 包 API：build_sam3_image_model + Sam3Processor。
        # auto 模式只在显式给出 repo_dir 时优先尝试 official，避免误绕过本地 HF 模型目录。
        if backend == "official" or (backend == "auto" and self.cfg.sam3_repo_dir):
            try:
                self._init_official_backend()
                return
            except Exception as exc:
                errors.append(f"official 后端不可用: {exc}")
                if backend == "official":
                    raise RuntimeError(errors[-1]) from exc

        # Hugging Face Transformers API：README 中也给出了等价用法。
        try:
            self._init_transformers_backend()
            return
        except Exception as exc:
            errors.append(f"transformers 后端不可用: {exc}")
            raise RuntimeError("SAM3 初始化失败；" + "；".join(errors)) from exc

    def _resolve_device(self, device_name: str) -> torch.device:
        """根据配置和 CUDA 可用性确定实际推理设备。"""
        if device_name.startswith("cuda") and not torch.cuda.is_available():
            print("[WARN] CUDA 不可用，自动切换到 CPU")
            return torch.device("cpu")
        return torch.device(device_name)

    def _resolve_autocast_dtype(self, dtype_name: str) -> torch.dtype | None:
        """解析 official 后端推理精度；官方 image 示例默认使用 bfloat16 autocast。"""
        name = str(dtype_name or "none").lower()
        if name in {"none", "off", "false", "float32", "fp32"}:
            return None
        if name in {"bfloat16", "bf16"}:
            return torch.bfloat16
        if name in {"float16", "fp16", "half"}:
            return torch.float16
        raise ValueError("sam3_autocast_dtype 只能是 bfloat16 / float16 / float32 / none")

    def _official_autocast_context(self):
        """按官方示例为 CUDA 推理启用 autocast，避免 BF16 激活和 FP32 权重 dtype 不一致。"""
        if self.backend != "official" or self.autocast_dtype is None or self.device.type != "cuda":
            return torch.autocast(device_type="cuda", enabled=False)
        return torch.autocast(device_type="cuda", dtype=self.autocast_dtype)

    def _init_official_backend(self) -> None:
        """初始化官方 sam3 repo 的 image processor。"""
        if self.cfg.sam3_repo_dir:
            repo_dir = pathlib.Path(self.cfg.sam3_repo_dir).expanduser().resolve()
            if str(repo_dir) not in sys.path:
                sys.path.insert(0, str(repo_dir))

        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        self.model = self._build_official_model(build_sam3_image_model)
        self.model.eval()
        try:
            self.model.to(self.device)
        except Exception:
            # 官方实现可能在 builder 内部已经处理设备。
            pass

        # official processor 内部会先按 confidence_threshold 过滤候选；
        # 接入 YAML 的 sam3_score_threshold，方便直接调检测阈值。
        self.processor = Sam3Processor(
            self.model,
            device=str(self.device),
            confidence_threshold=float(self.cfg.sam3_score_threshold),
        )
        self.backend = "official"
        print("[INFO] 使用 official sam3 后端")

    def _build_official_model(self, builder: Any) -> Any:
        """适配不同版本 official builder 的 checkpoint 参数名。"""
        ckpt = str(pathlib.Path(self.cfg.sam3_checkpoint).expanduser()) if self.cfg.sam3_checkpoint else ""
        sig = inspect.signature(builder)
        kwargs_candidates: list[dict[str, Any]] = []

        if ckpt:
            for key in ("checkpoint_path", "ckpt_path", "checkpoint", "model_path", "weights_path"):
                if key in sig.parameters:
                    kwargs = {key: ckpt}
                    if "device" in sig.parameters:
                        kwargs["device"] = str(self.device)
                    if "load_from_HF" in sig.parameters:
                        kwargs["load_from_HF"] = False
                    kwargs_candidates.append(kwargs)

        default_kwargs: dict[str, Any] = {}
        if "device" in sig.parameters:
            default_kwargs["device"] = str(self.device)
        kwargs_candidates.append(default_kwargs)

        last_err: Exception | None = None
        for kwargs in kwargs_candidates:
            try:
                model = builder(**kwargs)
                if ckpt and not kwargs:
                    self._try_manual_load_state_dict(model, ckpt)
                return model
            except Exception as exc:
                last_err = exc

        raise RuntimeError(f"SAM3 官方模型构建失败: {last_err}")

    def _try_manual_load_state_dict(self, model: Any, ckpt_path: str) -> None:
        """当 builder 不支持 checkpoint 参数时，尝试手动加载权重。"""
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state = ckpt
        if isinstance(ckpt, dict):
            for key in ("model", "state_dict", "model_state_dict"):
                if key in ckpt:
                    state = ckpt[key]
                    break
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"[INFO] SAM3 检查点加载: missing={len(missing)}, unexpected={len(unexpected)}")

    def _init_transformers_backend(self) -> None:
        """初始化 transformers 的 Sam3Model/Sam3Processor。"""
        from transformers import Sam3Model, Sam3Processor

        model_path = self.cfg.sam3_model or self.cfg.sam3_checkpoint or "facebook/sam3"
        self.processor = Sam3Processor.from_pretrained(model_path)
        self.model = Sam3Model.from_pretrained(model_path).to(self.device)
        self.model.eval()
        self.backend = "transformers"
        print(f"[INFO] 使用 transformers sam3 后端: {model_path}")

    @torch.no_grad()
    def segment_by_text(self, image_bgr: np.ndarray, text_prompt: str) -> list[dict[str, Any]]:
        """直接用 SAM3 文本提示检测并分割所有匹配实例。"""
        if not text_prompt:
            raise ValueError("sam3_text_prompt 不能为空；SAM3 需要文本提示来确定目标类别")

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)

        if self.backend == "official":
            output = self._run_official(image_pil, text_prompt)
        else:
            output = self._run_transformers(image_pil, text_prompt, image_bgr.shape[:2])

        return self._normalize_instances(output, image_bgr.shape[:2])

    def _run_official(self, image_pil: Image.Image, text_prompt: str) -> dict[str, Any]:
        """调用官方 sam3 processor 的 set_text_prompt。"""
        with self._official_autocast_context():
            state = self.processor.set_image(image_pil)
            try:
                return self.processor.set_text_prompt(state=state, prompt=text_prompt)
            except TypeError:
                # 兼容较旧或略有差异的方法签名。
                return self.processor.set_text_prompt(state, text_prompt)

    def _run_transformers(self, image_pil: Image.Image, text_prompt: str, hw: tuple[int, int]) -> dict[str, Any]:
        """调用 transformers 后端并做官方后处理，得到原图尺寸的实例结果。"""
        h, w = hw
        inputs = self.processor(images=image_pil, text=text_prompt, return_tensors="pt").to(self.device)

        outputs = self.model(**inputs)
        original_sizes = inputs.get("original_sizes")
        target_sizes = original_sizes.tolist() if original_sizes is not None else [[h, w]]
        results = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=float(self.cfg.sam3_score_threshold),
            mask_threshold=float(self.cfg.sam3_mask_threshold),
            target_sizes=target_sizes,
        )
        return results[0]

    def _normalize_instances(self, output: dict[str, Any], hw: tuple[int, int]) -> list[dict[str, Any]]:
        """统一不同后端输出格式，返回 mask/bbox/score 列表。"""
        h, w = hw
        masks_np = self._normalize_masks(to_numpy(output.get("masks")), hw)
        if masks_np is None or masks_np.shape[0] == 0:
            return []

        scores_np = to_numpy(output.get("scores"))
        if scores_np is None:
            scores_np = np.ones((masks_np.shape[0],), dtype=np.float32)
        scores_np = np.asarray(scores_np, dtype=np.float32).reshape(-1)

        boxes_np = to_numpy(output.get("boxes"))
        if boxes_np is not None:
            boxes_np = np.asarray(boxes_np, dtype=np.float32)
            boxes_np = np.squeeze(boxes_np)
            if boxes_np.ndim == 1:
                boxes_np = boxes_np[None, :]

        instances: list[dict[str, Any]] = []
        for idx, mask in enumerate(masks_np):
            score = float(scores_np[idx]) if idx < len(scores_np) else 1.0
            if score < float(self.cfg.sam3_score_threshold):
                continue

            if boxes_np is not None and idx < len(boxes_np) and len(boxes_np[idx]) == 4:
                bbox = clip_bbox_xyxy(boxes_np[idx].tolist(), w, h)
            else:
                bbox = mask_to_bbox_xyxy(mask, w, h)

            instances.append({"mask": mask, "bbox": bbox, "score": score})

        return instances

    def _normalize_masks(self, masks: np.ndarray | None, hw: tuple[int, int]) -> np.ndarray | None:
        """把模型输出的 mask 统一成 [N, H, W] 的 uint8 二值数组。"""
        if masks is None:
            return None

        h, w = hw
        masks_np = np.asarray(masks)
        if masks_np.size == 0:
            return None

        # 常见形状：[H,W]、[N,H,W]、[1,N,H,W]、[N,1,H,W]。
        if masks_np.ndim == 2:
            masks_np = masks_np[None, ...]
        elif masks_np.ndim == 4:
            if masks_np.shape[0] == 1:
                masks_np = masks_np[0]
            elif masks_np.shape[1] == 1:
                masks_np = masks_np[:, 0]
            else:
                masks_np = masks_np.reshape((-1,) + masks_np.shape[-2:])
        elif masks_np.ndim > 4:
            masks_np = masks_np.reshape((-1,) + masks_np.shape[-2:])

        fixed_masks: list[np.ndarray] = []
        for mask in masks_np:
            if mask.shape[:2] != (h, w):
                mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

            if mask.dtype == np.bool_:
                mask_bin = mask.astype(np.uint8) * 255
            else:
                mask_bin = (mask > float(self.cfg.sam3_mask_threshold)).astype(np.uint8) * 255

            fixed_masks.append(mask_bin)

        return np.stack(fixed_masks, axis=0)


# =========================================================
# 管道
# =========================================================

class SAM3InstancePipeline:
    """图片批处理管道：读取图片 -> SAM3 检测分割 -> 保存结果。"""

    def __init__(self, cfg: SAM3InstanceConfig):
        self.cfg = cfg

        if not cfg.input:
            raise ValueError("config.input 不能为空")
        if not cfg.sam3_text_prompt:
            raise ValueError("config.sam3_text_prompt 不能为空")

        self.output_dir = ensure_dir(pathlib.Path(cfg.output).expanduser())
        self.mask_dir = self.output_dir / "masks"
        self.preview_dir = self.output_dir / "preview"
        self.crop_dir = self.output_dir / "crops"

        if cfg.clean_output and self.output_dir.exists():
            for d in (self.mask_dir, self.preview_dir, self.crop_dir):
                if d.exists():
                    shutil.rmtree(d)

        ensure_dir(self.mask_dir)
        if cfg.save_preview:
            ensure_dir(self.preview_dir)
        if cfg.save_crops:
            ensure_dir(self.crop_dir)

        self.segmenter = SAM3InstanceSegmenter(cfg)
        self.global_results = {
            "config": self._serialize_config(cfg),
            "images": [],
        }

    def _serialize_config(self, cfg: SAM3InstanceConfig) -> dict[str, Any]:
        """保存和本次推理相关的配置，便于复现实验。"""
        data = asdict(cfg)
        data["output"] = str(self.output_dir)
        return data

    def run(self) -> None:
        """运行整条图片处理管道。"""
        images = load_images(self.cfg.input)
        if not images:
            raise RuntimeError(f"未找到输入图片: {self.cfg.input}")

        print(f"[INFO] SAM3 文本提示: {self.cfg.sam3_text_prompt}")
        print(f"[INFO] 处理 {len(images)} 张图片")

        for img_idx, img_path in enumerate(images, start=1):
            print(f"[INFO] [{img_idx}/{len(images)}] {img_path}")
            self.process_one(img_path)

        if self.cfg.save_json:
            results_file = self.output_dir / "results.json"
            with open(results_file, "w", encoding="utf-8") as f:
                json.dump(self.global_results, f, indent=2, ensure_ascii=False)
            print(f"[INFO] 已保存全局结果: {results_file}")

        print(f"[INFO] 完成。输出目录: {self.output_dir}")

    def process_one(self, img_path: pathlib.Path) -> None:
        """处理单张图片，并把每个 SAM3 实例单独保存。"""
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] 无法读取图片: {img_path}")
            return

        h, w = img.shape[:2]
        stem = make_unique_stem(img_path)
        preview = img.copy()

        image_result: dict[str, Any] = {
            "image_path": str(img_path),
            "stem": stem,
            "size": [w, h],
            "text_prompt": self.cfg.sam3_text_prompt,
            "detections": [],
        }

        instances = self.segmenter.segment_by_text(img, self.cfg.sam3_text_prompt)
        print(f"[INFO] SAM3 检测分割到 {len(instances)} 个候选实例")

        valid_count = 0
        for inst_idx, inst in enumerate(instances):
            bbox = pad_bbox_xyxy(inst["bbox"], self.cfg.bbox_padding, w, h)
            x1, y1, x2, y2 = bbox
            if (x2 - x1) < self.cfg.min_box_size or (y2 - y1) < self.cfg.min_box_size:
                continue

            mask = postprocess_mask(inst["mask"], self.cfg, bbox)
            area = mask_area(mask)
            if area < self.cfg.min_mask_area:
                print(f"[INFO] 跳过过小的掩码: inst_idx={inst_idx}, area={area}")
                continue

            keep, reason, context_stats = passes_candidate_filters(img, bbox, area, self.cfg)
            if not keep:
                print(f"[INFO] 跳过候选: inst_idx={inst_idx}, {reason}")
                continue

            if self.cfg.save_crops:
                crop = img[int(y1):int(y2), int(x1):int(x2)]
                if crop.size > 0:
                    cv2.imwrite(str(self.crop_dir / f"{stem}_{valid_count:03d}.jpg"), crop)

            mask_path = self.mask_dir / f"{stem}_{valid_count:03d}.png"
            cv2.imwrite(str(mask_path), mask)

            detection_result = {
                "mask_id": valid_count,
                "mask_file": mask_path.name,
                "bbox": [round(float(v), 2) for v in bbox],
                "sam3_score": round(float(inst["score"]), 3),
                "area_pixels": int(area),
            }
            if context_stats:
                detection_result["context_mean"] = round(float(context_stats["mean"]), 2)
                detection_result["context_dark_ratio"] = round(float(context_stats["dark_ratio"]), 3)
            image_result["detections"].append(detection_result)

            if self.cfg.save_preview:
                preview = draw_overlay(
                    preview,
                    mask,
                    bbox,
                    f"{self.cfg.class_name} sam3={inst['score']:.2f}",
                )

            print(f"[INFO] 已保存掩码: {mask_path.name}, area={area}, sam3={inst['score']:.2f}")
            valid_count += 1

        if self.cfg.save_preview:
            preview_path = self.preview_dir / f"{stem}.jpg"
            cv2.imwrite(str(preview_path), preview)
            image_result["preview_file"] = preview_path.name

        self.global_results["images"].append(image_result)

        if valid_count == 0:
            print(f"[INFO] 未找到有效的掩码: {img_path}")


# =========================================================
# 命令行接口
# =========================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="SAM3 文本提示实例检测分割",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  基础用法:
    python test/qwen_sam3_instance_seg.py --config config/qwen_sam3.yaml

  覆盖 SAM3 文本提示:
    python test/qwen_sam3_instance_seg.py --config config/qwen_sam3.yaml \\
        --text-prompt "white ellipse object"

  处理自定义输入文件夹:
    python test/qwen_sam3_instance_seg.py --config config/qwen_sam3.yaml \\
        --input data/rgb/
        """,
    )

    parser.add_argument("--config", "--cfg", required=True, help="YAML 配置文件路径")
    parser.add_argument("--input", help="覆盖输入路径（文件或文件夹）")
    parser.add_argument("--output", help="覆盖输出目录")
    parser.add_argument("--text-prompt", help="覆盖 SAM3 检测分割文本提示")
    parser.add_argument("--detect-query", help="兼容旧参数：等价于 --text-prompt")
    parser.add_argument("--sam3-device", help="覆盖 SAM3 设备，例如 cuda:0 / cpu")
    parser.add_argument("--sam3-backend", choices=["auto", "transformers", "official"], help="覆盖 SAM3 后端")

    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.input:
        cfg.input = args.input
    if args.output:
        cfg.output = args.output
    if args.text_prompt:
        cfg.sam3_text_prompt = args.text_prompt
    if args.detect_query:
        cfg.sam3_text_prompt = args.detect_query
    if args.sam3_device:
        cfg.sam3_device = args.sam3_device
    if args.sam3_backend:
        cfg.sam3_backend = args.sam3_backend

    pipeline = SAM3InstancePipeline(cfg)
    pipeline.run()


if __name__ == "__main__":
    main()
