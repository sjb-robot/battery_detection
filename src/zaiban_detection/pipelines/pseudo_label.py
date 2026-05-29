from __future__ import annotations

import argparse
import json
import pathlib
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any

import yaml

from zaiban_detection.datasets.sam3_format import (
    bbox_xyxy_to_xywh,
    build_labelstudio_task,
    build_ls_local_url,
    build_polygon_result,
    build_rectangle_result,
    coco_file_name,
    export_image_for_ls,
    mask_to_polygon,
    pad_bbox_xyxy,
    polygon_area,
    polygon_to_bbox_xyxy,
    postprocess_mask,
)
from zaiban_detection.utils.io import clean_output_dir, ensure_dir, ensure_input_output_safe, load_images, make_unique_stem, str2bool


@dataclass
class PseudoLabelConfig:
    method: str = "sam3"
    task: str = "segmentation"
    input: str = ""
    output: str = "outputs/pseudo_labels/run"
    clean_output: bool = True

    ls_local_root: str = "."
    ls_path_prefix: str = ""
    ls_image_mode: str = "source"
    ls_image_subdir: str = "ls_images"
    ls_to_name: str = "image"
    ls_rect_from_name: str = "bbox"
    ls_poly_from_name: str = "polygon"

    labelstudio_export_mode: str = "annotations"
    labelstudio_result_origin: str | None = None
    labelstudio_lead_time: float = 0.0
    labelstudio_ground_truth: bool = False
    class_name: str = "box"
    coco_file_name_mode: str = "name"

    qwen_model: str = ""
    sam_model: str = ""
    detect_query: str = "detect the rough bounding box of the box"
    qwen_max_new_tokens: int = 64
    threshold_value: int = 75
    min_polygon_area: float = 20.0

    sam3_backend: str = "auto"
    sam3_repo_dir: str = "src/models/sam3-main"
    sam3_checkpoint: str = "src/models/sam3/sam3.pt"
    sam3_model: str = "src/models/sam3"
    text_prompt: str = "The entire grey box containing black materials"
    score_threshold: float = 0.5
    mask_threshold: float = 0.5
    autocast_dtype: str = "bfloat16"

    rfdetr_backend: str = "pth"
    rfdetr_task: str = "detection"
    model_path: str = ""
    size: str = "small"
    rfdetr_threshold: float = 0.5
    input_shape: list[int] | None = None
    num_select: int | None = None
    device: str = "cuda:0"
    providers: list[str] | None = None
    verbose: bool = False
    optimize: bool = False

    bbox_padding: int = 0
    min_box_size: int = 2
    max_box_size: int = 0
    min_mask_area: int = 20
    max_mask_area: int = 0
    open_ksize: int = 3
    close_ksize: int = 3
    restrict_mask_to_bbox: bool = False
    use_mask_bbox_for_segmentation: bool = True
    polygon_epsilon_ratio: float = 0.001

    save_preview: bool = True
    save_masks: bool = True
    save_crops: bool = False


def _defaults() -> dict[str, Any]:
    return asdict(PseudoLabelConfig())


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def load_yaml_config(config_path: str | None, version: str | None) -> tuple[dict[str, Any], str | None]:
    if not config_path:
        return {}, None

    path = pathlib.Path(config_path).expanduser()
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if "versions" in raw:
        versions = raw.get("versions") or {}
        if not isinstance(versions, dict) or not versions:
            raise ValueError("config versions must be a non-empty mapping")

        selected = version or raw.get("active_version") or raw.get("default_version") or next(iter(versions))
        if selected not in versions:
            raise ValueError(f"unknown version: {selected}; available: {', '.join(versions)}")

        common = raw.get("common") or {}
        cfg = deep_merge(common, versions[selected] or {})
        return cfg, selected

    if "pseudo_label" in raw and isinstance(raw["pseudo_label"], dict):
        return dict(raw["pseudo_label"]), version
    if "sam3_pseudo_label" in raw and isinstance(raw["sam3_pseudo_label"], dict):
        return dict(raw["sam3_pseudo_label"]), version
    return dict(raw), version


def _normalize_method_fields(data: dict[str, Any]) -> dict[str, Any]:
    data = dict(data)
    method = data.get("method")
    if method == "sam3_detection":
        data["method"] = "sam3"
        data["task"] = "detection"
    elif method == "sam3_segmentation":
        data["method"] = "sam3"
        data["task"] = "segmentation"
    if data.get("sam3_text_prompt") and not data.get("text_prompt"):
        data["text_prompt"] = data["sam3_text_prompt"]
    if data.get("detect_query") and data.get("method") == "sam3" and not data.get("text_prompt"):
        data["text_prompt"] = data["detect_query"]
    data.pop("sam3_text_prompt", None)
    return data


def make_config(config_path: str | None, version: str | None, overrides: dict[str, Any]) -> tuple[PseudoLabelConfig, str | None]:
    yaml_cfg, selected = load_yaml_config(config_path, version)
    merged = deep_merge(_defaults(), _normalize_method_fields(yaml_cfg))
    for key, value in overrides.items():
        if value is not None:
            merged[key] = value

    merged = _normalize_method_fields(merged)
    valid = set(PseudoLabelConfig.__dataclass_fields__)
    unknown = sorted(set(merged) - valid)
    if unknown:
        raise ValueError(f"unknown config fields: {unknown}")

    if merged["labelstudio_result_origin"] is None:
        merged["labelstudio_result_origin"] = (
            "manual" if merged["labelstudio_export_mode"] == "annotations" else "prediction"
        )

    cfg = PseudoLabelConfig(**merged)
    validate_config(cfg)
    return cfg, selected


def validate_config(cfg: PseudoLabelConfig) -> None:
    if cfg.method not in {"sam3", "qwen_sam2", "qwen_threshold", "rfdetr"}:
        raise ValueError("method must be one of: sam3, qwen_sam2, qwen_threshold, rfdetr")
    if cfg.task not in {"detection", "segmentation"}:
        raise ValueError("task must be detection or segmentation")
    if cfg.rfdetr_task not in {"detection", "segmentation"}:
        raise ValueError("rfdetr_task must be detection or segmentation")
    if cfg.ls_image_mode not in {"source", "output"}:
        raise ValueError("ls_image_mode must be source or output")
    if cfg.labelstudio_export_mode not in {"predictions", "annotations"}:
        raise ValueError("labelstudio_export_mode must be predictions or annotations")
    if cfg.labelstudio_result_origin not in {"prediction", "manual"}:
        raise ValueError("labelstudio_result_origin must be prediction or manual")
    if cfg.coco_file_name_mode not in {"name", "relative_to_ls_root", "absolute"}:
        raise ValueError("coco_file_name_mode must be name, relative_to_ls_root, or absolute")
    if not cfg.input:
        raise ValueError("input is required")
    if not cfg.output:
        raise ValueError("output is required")
    if not cfg.ls_local_root:
        raise ValueError("ls_local_root is required")
    if cfg.method == "sam3" and not cfg.text_prompt:
        raise ValueError("text_prompt is required for sam3")
    if cfg.method in {"qwen_sam2", "qwen_threshold"} and not cfg.detect_query:
        raise ValueError("detect_query is required for qwen methods")


class PseudoLabelPipeline:
    def __init__(self, cfg: PseudoLabelConfig, selected_version: str | None = None):
        self.cfg = cfg
        self.selected_version = selected_version
        self.output_dir = pathlib.Path(cfg.output).expanduser()
        ensure_input_output_safe(pathlib.Path(cfg.input).expanduser(), self.output_dir)

        if cfg.clean_output:
            clean_output_dir(self.output_dir, cfg.ls_image_subdir)

        ensure_dir(self.output_dir)
        self.preview_dir = ensure_dir(self.output_dir / "preview") if cfg.save_preview else self.output_dir / "preview"
        self.emit_masks = self._emits_segmentation()
        self.mask_dir = ensure_dir(self.output_dir / "masks") if self.emit_masks and cfg.save_masks else self.output_dir / "masks"
        self.crop_dir = ensure_dir(self.output_dir / "crops") if cfg.save_crops else self.output_dir / "crops"
        self.ls_image_dir = ensure_dir(self.output_dir / cfg.ls_image_subdir) if cfg.ls_image_mode == "output" else None

        self.sam3 = None
        self.qwen = None
        self.sam2 = None
        self.rfdetr = None
        self._init_models()

    def _emits_segmentation(self) -> bool:
        if self.cfg.method == "rfdetr":
            return self.cfg.rfdetr_task == "segmentation"
        if self.cfg.method == "sam3":
            return self.cfg.task == "segmentation"
        return self.cfg.method in {"qwen_sam2", "qwen_threshold"}

    def _init_models(self) -> None:
        if self.cfg.method == "sam3":
            from zaiban_detection.segmenters.sam3 import SAM3Predictor

            self.sam3 = SAM3Predictor(self.cfg)
        elif self.cfg.method in {"qwen_sam2", "qwen_threshold"}:
            from zaiban_detection.detectors.qwen import QwenVLDetector
            from zaiban_detection.segmenters.sam2 import SAM2BoxSegmenter

            self.qwen = QwenVLDetector(self.cfg.qwen_model, self.cfg.qwen_max_new_tokens)
            if self.cfg.method == "qwen_sam2":
                self.sam2 = SAM2BoxSegmenter(self.cfg.sam_model)
        elif self.cfg.method == "rfdetr":
            from zaiban_detection.detectors.rfdetr import RFDETRPseudoLabelDetector

            input_shape = None
            if self.cfg.input_shape is not None:
                input_shape = (int(self.cfg.input_shape[0]), int(self.cfg.input_shape[1]))
            self.rfdetr = RFDETRPseudoLabelDetector(
                model_path=self.cfg.model_path,
                backend=self.cfg.rfdetr_backend,
                task=self.cfg.rfdetr_task,
                size=self.cfg.size,
                threshold=self.cfg.rfdetr_threshold,
                input_shape=input_shape,
                num_select=self.cfg.num_select,
                optimize=self.cfg.optimize,
                device=self.cfg.device,
                providers=self.cfg.providers,
                verbose=self.cfg.verbose,
            )

    def run(self) -> None:
        images = load_images(self.cfg.input)
        if not images:
            raise RuntimeError(f"no images found: {self.cfg.input}")

        print(f"[INFO] selected_version: {self.selected_version}")
        print(f"[INFO] method: {self.cfg.method}")
        print(f"[INFO] output segmentation: {self.emit_masks}")
        print(f"[INFO] class_name: {self.cfg.class_name}")
        print(f"[INFO] total images: {len(images)}")

        tasks: list[dict[str, Any]] = []
        coco: dict[str, Any] = {
            "images": [],
            "annotations": [],
            "categories": [{"id": 1, "name": self.cfg.class_name, "supercategory": self.cfg.class_name}],
        }

        ann_id = 1
        for img_id, img_path in enumerate(images, start=1):
            task, image_entry, annotations = self.process_one(img_id, ann_id, img_path)
            tasks.append(task)
            coco["images"].append(image_entry)
            coco["annotations"].extend(annotations)
            ann_id += len(annotations)

        with (self.output_dir / "labelstudio.json").open("w", encoding="utf-8") as f:
            json.dump(tasks, f, indent=2, ensure_ascii=False)
        with (self.output_dir / "coco.json").open("w", encoding="utf-8") as f:
            json.dump(coco, f, indent=2, ensure_ascii=False)

        print(f"[INFO] Done. Output at: {self.output_dir}")
        print(f"[INFO] Label Studio task file: {self.output_dir / 'labelstudio.json'}")
        print(f"[INFO] COCO file: {self.output_dir / 'coco.json'}")

    def process_one(
        self,
        img_id: int,
        ann_start_id: int,
        img_path: pathlib.Path,
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
        import cv2
        import numpy as np

        from zaiban_detection.visualization.sam3_preview import draw_bbox, draw_mask_overlay

        print(f"[INFO] [{img_id}] processing: {img_path}")
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"[WARN] failed to read image: {img_path}")
            image_entry = {"id": img_id, "file_name": img_path.name, "width": 0, "height": 0}
            task = build_labelstudio_task("", img_path, 0, 0, [], self.cfg.labelstudio_export_mode, 0.0, self.model_version())
            return task, image_entry, []

        height, width = image.shape[:2]
        instances = self._predict_instances(image, img_id)
        if not instances:
            print(f"[INFO] no raw instances: {img_path}")

        unique_stem = make_unique_stem(img_path)
        preview = image.copy()
        ls_results: list[dict[str, Any]] = []
        annotations: list[dict[str, Any]] = []
        ann_id = ann_start_id
        valid_count = 0

        for raw in instances:
            bbox_xyxy = pad_bbox_xyxy(raw["bbox_xyxy"], int(self.cfg.bbox_padding), width, height)
            bw = bbox_xyxy[2] - bbox_xyxy[0]
            bh = bbox_xyxy[3] - bbox_xyxy[1]
            if bw < self.cfg.min_box_size or bh < self.cfg.min_box_size:
                continue
            if self.cfg.max_box_size and (bw > self.cfg.max_box_size or bh > self.cfg.max_box_size):
                continue

            score = float(raw.get("score", 1.0))
            polygon: list[list[float]] = []
            area = float(bw * bh)

            if self.emit_masks:
                mask = raw.get("mask")
                if mask is None:
                    continue
                mask = postprocess_mask(mask, bbox_xyxy, self.cfg)
                mask_area = int((mask > 0).sum())
                if mask_area < self.cfg.min_mask_area:
                    continue
                if self.cfg.max_mask_area and mask_area > self.cfg.max_mask_area:
                    continue

                polygon = mask_to_polygon(mask, self.cfg.polygon_epsilon_ratio)
                if not polygon:
                    continue
                area = polygon_area(polygon)
                if area < float(self.cfg.min_polygon_area):
                    continue
                if self.cfg.use_mask_bbox_for_segmentation:
                    bbox_xyxy = polygon_to_bbox_xyxy(polygon, width, height)

                if self.cfg.save_masks:
                    cv2.imwrite(str(self.mask_dir / f"{unique_stem}_{valid_count:03d}.png"), mask)
                preview = draw_mask_overlay(preview, mask, bbox_xyxy, f"{self.cfg.class_name} {score:.2f}")
            else:
                if area < float(self.cfg.min_polygon_area):
                    continue
                preview = draw_bbox(preview, bbox_xyxy, f"{self.cfg.class_name} {score:.2f}")

            if self.cfg.save_crops:
                x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
                crop = image[y1:y2, x1:x2]
                if crop.size > 0:
                    cv2.imwrite(str(self.crop_dir / f"{unique_stem}_{valid_count:03d}.jpg"), crop)

            bbox_xywh = bbox_xyxy_to_xywh(bbox_xyxy)
            ls_results.append(
                build_rectangle_result(
                    img_id,
                    valid_count,
                    width,
                    height,
                    bbox_xywh,
                    score,
                    self.cfg.class_name,
                    self.cfg.ls_rect_from_name,
                    self.cfg.ls_to_name,
                    self.cfg.labelstudio_result_origin or "prediction",
                )
            )
            if self.emit_masks:
                ls_results.append(
                    build_polygon_result(
                        img_id,
                        valid_count,
                        width,
                        height,
                        polygon,
                        score,
                        self.cfg.class_name,
                        self.cfg.ls_poly_from_name,
                        self.cfg.ls_to_name,
                        self.cfg.labelstudio_result_origin or "prediction",
                    )
                )

            coco_ann: dict[str, Any] = {
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1,
                "bbox": bbox_xywh,
                "area": float(area),
                "iscrowd": 0,
                "score": score,
            }
            if self.emit_masks:
                coco_ann["segmentation"] = [np.asarray(polygon, dtype=np.float32).reshape(-1).tolist()]
            annotations.append(coco_ann)
            ann_id += 1
            valid_count += 1

        if valid_count == 0:
            print(f"[INFO] no valid instances after postprocess: {img_path}")

        if self.cfg.save_preview:
            cv2.imwrite(str(self.preview_dir / f"{unique_stem}.jpg"), preview)

        image_for_ls = img_path
        if self.ls_image_dir is not None:
            image_for_ls = export_image_for_ls(img_path, self.ls_image_dir)
        image_ref = build_ls_local_url(
            image_for_ls,
            pathlib.Path(self.cfg.ls_local_root).expanduser(),
            self.cfg.ls_path_prefix,
        )

        image_entry = {"id": img_id, "file_name": coco_file_name(img_path, self.cfg), "width": width, "height": height}
        task = build_labelstudio_task(
            image_ref=image_ref,
            img_path=img_path,
            width=width,
            height=height,
            results=ls_results,
            export_mode=self.cfg.labelstudio_export_mode,
            result_score=1.0 if valid_count else 0.0,
            model_version=self.model_version(),
            ground_truth=self.cfg.labelstudio_ground_truth,
            lead_time=self.cfg.labelstudio_lead_time,
        )
        return task, image_entry, annotations

    def _predict_instances(self, image: np.ndarray, img_id: int) -> list[dict[str, Any]]:
        import numpy as np

        if self.cfg.method == "sam3":
            return self.sam3.predict(image, self.cfg.text_prompt)
        if self.cfg.method in {"qwen_sam2", "qwen_threshold"}:
            from zaiban_detection.segmenters.sam2 import roi_threshold_mask

            boxes = self.qwen.predict(image, self.cfg.detect_query)
            instances: list[dict[str, Any]] = []
            for box in boxes:
                mask = None
                if self.cfg.method == "qwen_sam2":
                    mask = self.sam2.predict_mask(image, box["bbox_xyxy"], img_id)
                if mask is None or not np.any(mask):
                    mask = roi_threshold_mask(
                        image,
                        box["bbox_xyxy"],
                        self.cfg.threshold_value,
                        self.cfg.open_ksize,
                        self.cfg.close_ksize,
                    )
                instances.append({**box, "mask": mask})
            return instances
        return self.rfdetr.predict(image)

    def model_version(self) -> str:
        if self.cfg.method == "sam3":
            return f"sam3-{self.cfg.task}"
        if self.cfg.method == "rfdetr":
            return f"rfdetr-{self.cfg.rfdetr_backend}-{self.cfg.rfdetr_task}"
        return self.cfg.method


def _arg_bool(value: Any) -> bool:
    try:
        return str2bool(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified pseudo-label generator")
    parser.add_argument("--config", "--cfg", default="configs/pseudo_label/pseudo_label_versions.yaml")
    parser.add_argument("--version", default=None)

    parser.add_argument("--method", choices=["sam3", "sam3_detection", "sam3_segmentation", "qwen_sam2", "qwen_threshold", "rfdetr"], default=None)
    parser.add_argument("--task", choices=["detection", "segmentation"], default=None)
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--ls_local_root", default=None)
    parser.add_argument("--ls_path_prefix", default=None)
    parser.add_argument("--ls_image_mode", choices=["source", "output"], default=None)
    parser.add_argument("--ls_image_subdir", default=None)
    parser.add_argument("--ls_to_name", default=None)
    parser.add_argument("--ls_rect_from_name", default=None)
    parser.add_argument("--ls_poly_from_name", default=None)
    parser.add_argument("--labelstudio_export_mode", choices=["predictions", "annotations"], default=None)
    parser.add_argument("--labelstudio_result_origin", choices=["prediction", "manual"], default=None)
    parser.add_argument("--labelstudio_lead_time", type=float, default=None)
    parser.add_argument("--labelstudio_ground_truth", type=_arg_bool, nargs="?", const=True, default=None)
    parser.add_argument("--class_name", default=None)
    parser.add_argument("--coco_file_name_mode", choices=["name", "relative_to_ls_root", "absolute"], default=None)
    parser.add_argument("--clean_output", type=_arg_bool, nargs="?", const=True, default=None)

    parser.add_argument("--qwen_model", default=None)
    parser.add_argument("--sam_model", default=None)
    parser.add_argument("--detect_query", default=None)
    parser.add_argument("--qwen_max_new_tokens", type=int, default=None)
    parser.add_argument("--threshold_value", type=int, default=None)
    parser.add_argument("--min_polygon_area", type=float, default=None)

    parser.add_argument("--sam3_backend", choices=["auto", "official", "transformers"], default=None)
    parser.add_argument("--sam3_repo_dir", default=None)
    parser.add_argument("--sam3_checkpoint", default=None)
    parser.add_argument("--sam3_model", default=None)
    parser.add_argument("--text_prompt", default=None)
    parser.add_argument("--score_threshold", type=float, default=None)
    parser.add_argument("--mask_threshold", type=float, default=None)
    parser.add_argument("--autocast_dtype", choices=["bfloat16", "float16", "float32", "none"], default=None)

    parser.add_argument("--rfdetr_backend", choices=["pth", "onnx", "trt"], default=None)
    parser.add_argument("--rfdetr_task", choices=["detection", "segmentation"], default=None)
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--size", choices=["nano", "small", "medium", "large"], default=None)
    parser.add_argument("--rfdetr_threshold", type=float, default=None)
    parser.add_argument("--input_shape", type=int, nargs=2, default=None)
    parser.add_argument("--num_select", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--provider", action="append", dest="providers", default=None)
    parser.add_argument("--verbose", type=_arg_bool, nargs="?", const=True, default=None)
    parser.add_argument("--optimize", type=_arg_bool, nargs="?", const=True, default=None)

    parser.add_argument("--bbox_padding", type=int, default=None)
    parser.add_argument("--min_box_size", type=int, default=None)
    parser.add_argument("--max_box_size", type=int, default=None)
    parser.add_argument("--min_mask_area", type=int, default=None)
    parser.add_argument("--max_mask_area", type=int, default=None)
    parser.add_argument("--open_ksize", type=int, default=None)
    parser.add_argument("--close_ksize", type=int, default=None)
    parser.add_argument("--restrict_mask_to_bbox", type=_arg_bool, nargs="?", const=True, default=None)
    parser.add_argument("--use_mask_bbox_for_segmentation", type=_arg_bool, nargs="?", const=True, default=None)
    parser.add_argument("--polygon_epsilon_ratio", type=float, default=None)
    parser.add_argument("--save_preview", type=_arg_bool, nargs="?", const=True, default=None)
    parser.add_argument("--save_masks", type=_arg_bool, nargs="?", const=True, default=None)
    parser.add_argument("--save_crops", type=_arg_bool, nargs="?", const=True, default=None)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    overrides = {
        key: value
        for key, value in vars(args).items()
        if key not in {"config", "version", "providers"} and value is not None
    }
    if args.providers is not None:
        overrides["providers"] = args.providers

    cfg, selected = make_config(args.config, args.version, overrides)
    PseudoLabelPipeline(cfg, selected).run()
