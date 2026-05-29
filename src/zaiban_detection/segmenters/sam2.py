from __future__ import annotations

import numpy as np

from zaiban_detection.utils.local_models import import_robo_perception_class, resolve_local_model_arg


def mask_bbox_intersection(mask: np.ndarray, bbox_xyxy: list[float]) -> np.ndarray:
    height, width = mask.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    x1i, y1i = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
    x2i, y2i = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))

    clipped = np.zeros_like(mask, dtype=np.uint8)
    if x2i > x1i and y2i > y1i:
        clipped[y1i:y2i, x1i:x2i] = (mask[y1i:y2i, x1i:x2i] > 0).astype(np.uint8) * 255
    return clipped


def roi_threshold_mask(
    image_bgr: np.ndarray,
    bbox_xyxy: list[float],
    threshold_value: int,
    open_ksize: int,
    close_ksize: int,
) -> np.ndarray:
    import cv2

    height, width = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    x1i, y1i = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
    x2i, y2i = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))

    if x2i <= x1i or y2i <= y1i:
        return np.zeros((height, width), dtype=np.uint8)

    roi = image_bgr[y1i:y2i, x1i:x2i]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, roi_mask = cv2.threshold(gray, int(threshold_value), 255, cv2.THRESH_BINARY_INV)

    if open_ksize > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, kernel)

    if close_ksize > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, kernel)

    full_mask = np.zeros((height, width), dtype=np.uint8)
    full_mask[y1i:y2i, x1i:x2i] = roi_mask
    return full_mask


class SAM2BoxSegmenter:
    """SAM2 adapter that segments one bbox prompt at a time."""

    def __init__(self, model_name: str):
        segmenter_cls = import_robo_perception_class(
            "robo_perception.vision2d.segmentation",
            "SAM2Segmentation",
        )
        self.segmenter = segmenter_cls(model_name=resolve_local_model_arg(model_name))

    def predict_mask(self, image_bgr: np.ndarray, bbox_xyxy: list[float], image_id: int) -> np.ndarray | None:
        try:
            masks = self.segmenter.execute(image_bgr, image_id=image_id, bboxes=[bbox_xyxy])
        except TypeError as exc:
            if "image_id" not in str(exc):
                raise
            masks = self.segmenter.execute(image_bgr, bboxes=[bbox_xyxy])

        if masks is None:
            return None
        if isinstance(masks, np.ndarray):
            if masks.size == 0:
                return None
            mask = masks if masks.ndim == 2 else masks[0]
        else:
            if len(masks) == 0:
                return None
            mask = np.asarray(masks[0])

        mask = (mask.astype(np.uint8) > 0).astype(np.uint8) * 255
        return mask_bbox_intersection(mask, bbox_xyxy)
