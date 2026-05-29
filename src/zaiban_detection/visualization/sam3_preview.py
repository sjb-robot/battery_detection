from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np


def draw_bbox(img: np.ndarray, bbox: Iterable[float], label: str) -> np.ndarray:
    vis = img.copy()
    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(
        vis,
        label,
        (max(0, x1), max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return vis


def draw_mask_overlay(img: np.ndarray, mask: np.ndarray, bbox: Iterable[float], label: str) -> np.ndarray:
    vis = img.copy()
    mask_bool = mask > 0
    overlay = vis.copy()
    overlay[mask_bool] = (0, 0, 255)
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    return draw_bbox(vis, bbox, label)
