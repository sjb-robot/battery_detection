from __future__ import annotations

import contextlib
import inspect
import pathlib
import sys
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from zaiban_detection.datasets.sam3_format import clip_bbox_xyxy, mask_to_bbox_xyxy


def _to_numpy(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if torch.is_tensor(value):
        tensor = value.detach()
        if tensor.dtype in {torch.float16, torch.bfloat16}:
            tensor = tensor.float()
        return tensor.cpu().numpy()
    return np.asarray(value)


class SAM3Predictor:
    """SAM3 文本提示实例检测 / 分割封装。"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = self._resolve_device(cfg.device)
        self.autocast_dtype = self._resolve_autocast_dtype(cfg.autocast_dtype)
        self.backend = ""
        self.model = None
        self.processor = None

        backend = cfg.sam3_backend.lower()
        if backend not in {"auto", "official", "transformers"}:
            raise ValueError("sam3_backend 只能是 auto / official / transformers")

        errors: list[str] = []

        try_official = backend == "official" or (backend == "auto" and (bool(cfg.sam3_repo_dir) or bool(cfg.sam3_checkpoint)))
        if try_official:
            try:
                self._init_official()
                return
            except Exception as exc:
                errors.append(f"official 后端初始化失败: {exc}")
                if backend == "official":
                    raise RuntimeError(errors[-1]) from exc

        try:
            self._init_transformers()
        except Exception as exc:
            errors.append(f"transformers 后端初始化失败: {exc}")
            raise RuntimeError("SAM3 初始化失败；" + "；".join(errors)) from exc

    def _resolve_device(self, device_name: str) -> torch.device:
        if str(device_name).startswith("cuda") and not torch.cuda.is_available():
            print("[WARN] CUDA 不可用，自动切换到 CPU")
            return torch.device("cpu")
        return torch.device(device_name)

    def _resolve_autocast_dtype(self, dtype_name: str) -> torch.dtype | None:
        name = str(dtype_name or "none").lower()
        if name in {"none", "off", "false", "float32", "fp32"}:
            return None
        if name in {"bfloat16", "bf16"}:
            return torch.bfloat16
        if name in {"float16", "fp16", "half"}:
            return torch.float16
        raise ValueError("autocast_dtype 只能是 bfloat16 / float16 / float32 / none")

    def _autocast_context(self):
        if self.device.type != "cuda" or self.autocast_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.autocast_dtype)

    def _init_official(self) -> None:
        if self.cfg.sam3_repo_dir:
            repo_dir = pathlib.Path(self.cfg.sam3_repo_dir).expanduser().resolve()
            if not repo_dir.exists():
                raise FileNotFoundError(f"sam3_repo_dir 不存在: {repo_dir}")
            if str(repo_dir) not in sys.path:
                sys.path.insert(0, str(repo_dir))

        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        self.model = self._build_official_model(build_sam3_image_model)
        self.model.eval()
        try:
            self.model.to(self.device)
        except Exception:
            pass

        processor_candidates = [
            dict(device=str(self.device), confidence_threshold=float(self.cfg.score_threshold)),
            dict(confidence_threshold=float(self.cfg.score_threshold)),
            dict(device=str(self.device)),
            {},
        ]
        last_err: Exception | None = None
        for kwargs in processor_candidates:
            try:
                self.processor = Sam3Processor(self.model, **kwargs)
                break
            except Exception as exc:
                last_err = exc
        if self.processor is None:
            raise RuntimeError(f"Sam3Processor 初始化失败: {last_err}")

        self.backend = "official"
        print("[INFO] 使用 official SAM3 后端")

    def _build_official_model(self, builder: Any) -> Any:
        ckpt = str(pathlib.Path(self.cfg.sam3_checkpoint).expanduser()) if self.cfg.sam3_checkpoint else ""
        if ckpt and not pathlib.Path(ckpt).exists():
            raise FileNotFoundError(f"sam3_checkpoint 不存在: {ckpt}")

        sig = inspect.signature(builder)
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

        candidates: list[dict[str, Any]] = []
        if ckpt:
            for ckpt_key in ["checkpoint_path", "ckpt_path", "checkpoint", "model_path", "weights_path"]:
                if accepts_kwargs or ckpt_key in sig.parameters:
                    kwargs = {ckpt_key: ckpt}
                    if accepts_kwargs or "device" in sig.parameters:
                        kwargs["device"] = str(self.device)
                    if accepts_kwargs or "load_from_HF" in sig.parameters:
                        kwargs["load_from_HF"] = False
                    candidates.append(kwargs)

        default_kwargs: dict[str, Any] = {}
        if accepts_kwargs or "device" in sig.parameters:
            default_kwargs["device"] = str(self.device)
        if accepts_kwargs or "load_from_HF" in sig.parameters:
            default_kwargs["load_from_HF"] = False if ckpt else True
        candidates.append(default_kwargs)

        last_err: Exception | None = None
        for kwargs in candidates:
            try:
                model = builder(**kwargs)
                if ckpt and not any(k in kwargs for k in ["checkpoint_path", "ckpt_path", "checkpoint", "model_path", "weights_path"]):
                    self._try_manual_load_state_dict(model, ckpt)
                return model
            except Exception as exc:
                last_err = exc

        raise RuntimeError(f"build_sam3_image_model 调用失败: {last_err}")

    def _try_manual_load_state_dict(self, model: Any, ckpt_path: str) -> None:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state = ckpt
        if isinstance(ckpt, dict):
            for key in ["model", "state_dict", "model_state_dict"]:
                if key in ckpt:
                    state = ckpt[key]
                    break
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[INFO] 手动加载 SAM3 checkpoint: missing={len(missing)}, unexpected={len(unexpected)}")

    def _init_transformers(self) -> None:
        from transformers import Sam3Model, Sam3Processor

        model_path = self.cfg.sam3_model or "facebook/sam3"
        self.processor = Sam3Processor.from_pretrained(model_path)
        self.model = Sam3Model.from_pretrained(model_path).to(self.device)
        self.model.eval()
        self.backend = "transformers"
        print(f"[INFO] 使用 transformers SAM3 后端: {model_path}")

    @torch.no_grad()
    def predict(self, image_bgr: np.ndarray, text_prompt: str) -> list[dict[str, Any]]:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)
        h, w = image_bgr.shape[:2]

        if self.backend == "official":
            output = self._predict_official(image_pil, text_prompt)
        else:
            output = self._predict_transformers(image_pil, text_prompt, h, w)

        return self._normalize_output(output, h, w)

    def _predict_official(self, image_pil: Image.Image, text_prompt: str) -> dict[str, Any]:
        with self._autocast_context():
            state = self.processor.set_image(image_pil)
            try:
                return self.processor.set_text_prompt(state=state, prompt=text_prompt)
            except TypeError:
                return self.processor.set_text_prompt(state, text_prompt)

    def _predict_transformers(self, image_pil: Image.Image, text_prompt: str, h: int, w: int) -> dict[str, Any]:
        inputs = self.processor(images=image_pil, text=text_prompt, return_tensors="pt").to(self.device)
        with self._autocast_context():
            outputs = self.model(**inputs)

        original_sizes = inputs.get("original_sizes")
        target_sizes = original_sizes.tolist() if original_sizes is not None else [[h, w]]
        results = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=float(self.cfg.score_threshold),
            mask_threshold=float(self.cfg.mask_threshold),
            target_sizes=target_sizes,
        )
        return results[0]

    def _normalize_output(self, output: dict[str, Any], h: int, w: int) -> list[dict[str, Any]]:
        masks_np = self._normalize_masks(_to_numpy(output.get("masks")), h, w)
        boxes_np = _to_numpy(output.get("boxes"))
        scores_np = _to_numpy(output.get("scores"))

        if masks_np is None or masks_np.shape[0] == 0:
            return []

        if boxes_np is not None:
            boxes_np = np.asarray(boxes_np, dtype=np.float32).squeeze()
            if boxes_np.ndim == 1:
                boxes_np = boxes_np[None, :]
        if scores_np is None:
            scores_np = np.ones((masks_np.shape[0],), dtype=np.float32)
        scores_np = np.asarray(scores_np, dtype=np.float32).reshape(-1)

        instances: list[dict[str, Any]] = []
        for i, mask in enumerate(masks_np):
            score = float(scores_np[i]) if i < len(scores_np) else 1.0
            if score < float(self.cfg.score_threshold):
                continue

            if boxes_np is not None and i < len(boxes_np) and len(boxes_np[i]) == 4:
                bbox = clip_bbox_xyxy(boxes_np[i].tolist(), w, h)
            else:
                bbox = mask_to_bbox_xyxy(mask, w, h)

            instances.append({"bbox_xyxy": bbox, "mask": mask, "score": score})
        return instances

    def _normalize_masks(self, masks: np.ndarray | None, h: int, w: int) -> np.ndarray | None:
        if masks is None:
            return None
        arr = np.asarray(masks)
        if arr.size == 0:
            return None

        if arr.ndim == 2:
            arr = arr[None, ...]
        elif arr.ndim == 4:
            if arr.shape[0] == 1:
                arr = arr[0]
            elif arr.shape[1] == 1:
                arr = arr[:, 0]
            else:
                arr = arr.reshape((-1,) + arr.shape[-2:])
        elif arr.ndim > 4:
            arr = arr.reshape((-1,) + arr.shape[-2:])

        fixed: list[np.ndarray] = []
        for mask in arr:
            if mask.shape[:2] != (h, w):
                mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

            if mask.dtype == np.bool_:
                mask_bin = mask.astype(np.uint8) * 255
            else:
                mask_bin = (mask > float(self.cfg.mask_threshold)).astype(np.uint8) * 255

            fixed.append(mask_bin)

        if not fixed:
            return None
        return np.stack(fixed, axis=0)
