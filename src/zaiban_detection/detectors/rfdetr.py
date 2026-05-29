from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from zaiban_detection.datasets.sam3_format import clip_bbox_xyxy
from zaiban_detection.utils.local_models import LOCAL_MODELS_ROOT, add_local_models_root, add_local_package_path, prefer_official_rfdetr_source


def _mask_from_polygon(points: list[list[float]], height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    if len(points) < 3:
        return mask
    pts = np.asarray(points, dtype=np.int32).reshape(-1, 2)
    cv2.fillPoly(mask, [pts], 255)
    return mask


def _mask_from_bbox_xyxy(bbox_xyxy: list[float], height: int, width: int) -> np.ndarray:
    x1, y1, x2, y2 = clip_bbox_xyxy(bbox_xyxy, width, height)
    mask = np.zeros((height, width), dtype=np.uint8)
    x1i, y1i = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
    x2i, y2i = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))
    if x2i > x1i and y2i > y1i:
        mask[y1i:y2i, x1i:x2i] = 255
    return mask


class RFDETRInferenceDetector:
    """RF-DETR PTH/ONNX/TRT 推理适配器。"""

    def __init__(
        self,
        model_path: str = "",
        backend: str = "pth",
        task: str = "detection",
        size: str = "small",
        threshold: float = 0.5,
        input_shape: tuple[int, int] | None = None,
        num_select: int | None = None,
        optimize: bool = False,
        device: str = "cuda:0",
        providers: list[str] | None = None,
        verbose: bool = False,
    ):
        add_local_package_path(LOCAL_MODELS_ROOT.parent)
        add_local_models_root()
        prefer_official_rfdetr_source()

        from models.rfdetr import RFDETRPredictor

        if backend != "pth" and not model_path:
            raise ValueError("model_path is required when rfdetr_backend is onnx or trt")

        self.task = task
        self.predictor = RFDETRPredictor(
            model_path=model_path or None,
            backend=backend,
            task=task,
            size=size,
            threshold=threshold,
            input_shape=input_shape,
            num_select=num_select,
            optimize=optimize,
            device=device,
            providers=providers,
            verbose=verbose,
        )

    def predict_result(self, image_bgr: np.ndarray):
        """返回 RFDETRPredictor 的完整结果，供测试计时与可视化使用。"""
        return self.predictor.predict(image_bgr)

    def save_visualization(self, result, output_path) -> None:
        """保存 RF-DETR 内部生成的可视化图片。"""
        self.predictor.save_visualization(result, output_path)


class RFDETRPseudoLabelDetector(RFDETRInferenceDetector):
    """RF-DETR PTH/ONNX/TRT adapter for pseudo-label generation."""

    def predict(self, image_bgr: np.ndarray) -> list[dict[str, Any]]:
        height, width = image_bgr.shape[:2]
        result = self.predict_result(image_bgr)
        instances: list[dict[str, Any]] = []

        for ann in result.annotations:
            bbox = ann.get("bbox")
            if bbox is None or len(bbox) != 4:
                continue

            x, y, bw, bh = [float(v) for v in bbox]
            bbox_xyxy = clip_bbox_xyxy([x, y, x + bw, y + bh], width, height)
            if (bbox_xyxy[2] - bbox_xyxy[0]) < 2 or (bbox_xyxy[3] - bbox_xyxy[1]) < 2:
                continue

            instance: dict[str, Any] = {
                "bbox_xyxy": bbox_xyxy,
                "score": float(ann["score"]) if ann.get("score") is not None else 1.0,
            }

            if self.task == "segmentation":
                mask = None
                segmentation = ann.get("segmentation")
                if segmentation:
                    mask = np.zeros((height, width), dtype=np.uint8)
                    for polygon in segmentation:
                        points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2).tolist()
                        mask = np.maximum(mask, _mask_from_polygon(points, height, width))

                if mask is None or not np.any(mask):
                    mask = _mask_from_bbox_xyxy(bbox_xyxy, height, width)
                instance["mask"] = (mask > 0).astype(np.uint8) * 255

            instances.append(instance)

        return instances
