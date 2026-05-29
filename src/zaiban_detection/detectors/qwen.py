from __future__ import annotations

from typing import Any

import numpy as np

from zaiban_detection.datasets.sam3_format import clip_bbox_xyxy
from zaiban_detection.utils.local_models import import_robo_perception_class, resolve_local_model_arg


def _extract_bbox_xyxy(det: Any, width: int, height: int) -> list[float] | None:
    if isinstance(det, dict):
        if "bbox_xyxy" in det:
            raw = det["bbox_xyxy"]
            if raw is not None and len(raw) == 4:
                return clip_bbox_xyxy(raw, width, height)
        raw = det.get("bbox")
    else:
        raw = getattr(det, "bbox_xyxy", None)
        if raw is not None and len(raw) == 4:
            return clip_bbox_xyxy(raw, width, height)
        raw = getattr(det, "bbox", None)

    if raw is None or len(raw) != 4:
        return None

    x, y, bw, bh = [float(v) for v in raw]
    return clip_bbox_xyxy([x, y, x + bw, y + bh], width, height)


def _extract_score(det: Any) -> float:
    for key in ("score", "confidence", "conf"):
        value = det.get(key) if isinstance(det, dict) else getattr(det, key, None)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return 1.0


class QwenVLDetector:
    """Qwen-VL box detector adapter used by pseudo-label pipelines."""

    def __init__(self, model_name: str, max_new_tokens: int = 64):
        detector_cls = import_robo_perception_class(
            "robo_perception.vision2d.detection",
            "QWENVLObjectDetector",
        )
        self.detector = detector_cls(
            model_name=resolve_local_model_arg(model_name),
            max_new_tokens=int(max_new_tokens),
        )

    def predict(self, image_bgr: np.ndarray, query: str) -> list[dict[str, Any]]:
        height, width = image_bgr.shape[:2]
        detections = self.detector.execute(image_bgr, query)
        instances: list[dict[str, Any]] = []

        for det in detections:
            bbox_xyxy = _extract_bbox_xyxy(det, width, height)
            if bbox_xyxy is None:
                continue
            if (bbox_xyxy[2] - bbox_xyxy[0]) < 2 or (bbox_xyxy[3] - bbox_xyxy[1]) < 2:
                continue
            instances.append({"bbox_xyxy": bbox_xyxy, "score": _extract_score(det)})

        return instances
