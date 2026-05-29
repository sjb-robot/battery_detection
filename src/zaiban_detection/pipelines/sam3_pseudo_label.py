from __future__ import annotations

import argparse
import json
import pathlib
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
import yaml

from zaiban_detection.datasets.sam3_format import (
    bbox_xyxy_to_xywh,
    build_ls_local_url,
    coco_file_name,
    export_image_for_ls,
    mask_to_polygon,
    pad_bbox_xyxy,
    polygon_area,
    polygon_to_bbox_xyxy,
    postprocess_mask,
)
from zaiban_detection.segmenters.sam3 import SAM3Predictor
from zaiban_detection.utils.io import clean_output_dir, ensure_dir, ensure_input_output_safe, load_images, make_unique_stem, str2bool
from zaiban_detection.visualization.sam3_preview import draw_bbox, draw_mask_overlay


@dataclass
class SAM3PseudoLabelConfig:
    task: str = "segmentation"
    input: str = ""
    output: str = "outputs/sam3_pseudo"
    clean_output: bool = True

    ls_local_root: str = ""
    ls_path_prefix: str = ""
    ls_image_mode: str = "source"
    ls_image_subdir: str = "ls_images"
    ls_to_name: str = "image"
    ls_rect_from_name: str = "bbox"
    ls_poly_from_name: str = "polygon"

    labelstudio_export_mode: str = "annotations"
    labelstudio_result_origin: str = "manual"
    class_name: str = "box"
    coco_file_name_mode: str = "name"

    sam3_backend: str = "official"
    sam3_repo_dir: str = "/home/sjb/battery_detection/src/models/sam3-main"
    sam3_checkpoint: str = "/home/sjb/battery_detection/src/models/sam3/sam3.pt"
    sam3_model: str = "facebook/sam3"

    device: str = "cuda:0"
    autocast_dtype: str = "bfloat16"

    text_prompt: str = "white circular disk on the black rectangular workpiece"
    score_threshold: float = 0.5
    mask_threshold: float = 0.5

    bbox_padding: int = 0
    min_box_size: int = 2
    max_box_size: int = 0
    min_mask_area: int = 20
    max_mask_area: int = 0

    open_ksize: int = 0
    close_ksize: int = 0
    restrict_mask_to_bbox: bool = False
    use_mask_bbox_for_segmentation: bool = True
    polygon_epsilon_ratio: float = 0.001

    save_preview: bool = True
    save_masks: bool = True
    save_crops: bool = False


def load_config(config_path: str | None) -> SAM3PseudoLabelConfig:
    data: dict[str, Any] = {}
    if config_path:
        path = pathlib.Path(config_path).expanduser()
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        if "sam3_pseudo_label" in raw and isinstance(raw["sam3_pseudo_label"], dict):
            data = dict(raw["sam3_pseudo_label"])
        else:
            data = dict(raw)

    if data.get("method") in {"sam3_detection", "sam3_segmentation"} and not data.get("task"):
        data["task"] = "detection" if data["method"] == "sam3_detection" else "segmentation"
    if data.get("sam3_text_prompt") and not data.get("text_prompt"):
        data["text_prompt"] = data["sam3_text_prompt"]
    if data.get("detect_query") and not data.get("text_prompt"):
        data["text_prompt"] = data["detect_query"]

    ignored = {"method", "sam3_text_prompt", "detect_query"}
    for key in ignored:
        data.pop(key, None)

    valid = set(SAM3PseudoLabelConfig.__dataclass_fields__.keys())
    unknown = sorted(set(data.keys()) - valid)
    if unknown:
        raise ValueError(f"config 中存在未知字段: {unknown}")

    return SAM3PseudoLabelConfig(**data)


def apply_cli_overrides(cfg: SAM3PseudoLabelConfig, args: argparse.Namespace) -> SAM3PseudoLabelConfig:
    cfg_dict = asdict(cfg)
    for key, value in vars(args).items():
        if key == "config":
            continue
        if value is not None and key in cfg_dict:
            cfg_dict[key] = value
    return SAM3PseudoLabelConfig(**cfg_dict)


class SAM3PseudoLabelPipeline:
    """SAM3 批量伪标注管道。"""

    def __init__(self, cfg: SAM3PseudoLabelConfig):
        self.cfg = self._validate_config(cfg)
        self.output_dir = pathlib.Path(self.cfg.output).expanduser()

        ensure_input_output_safe(pathlib.Path(self.cfg.input).expanduser(), self.output_dir)

        if self.cfg.clean_output:
            clean_output_dir(self.output_dir, self.cfg.ls_image_subdir)

        ensure_dir(self.output_dir)
        self.preview_dir = ensure_dir(self.output_dir / "preview") if self.cfg.save_preview else self.output_dir / "preview"
        self.output_masks = self.cfg.task == "segmentation" and self.cfg.save_masks
        self.mask_dir = ensure_dir(self.output_dir / "masks") if self.output_masks else self.output_dir / "masks"
        self.crop_dir = ensure_dir(self.output_dir / "crops") if self.cfg.save_crops else self.output_dir / "crops"
        self.ls_image_dir = ensure_dir(self.output_dir / self.cfg.ls_image_subdir) if self.cfg.ls_image_mode == "output" else None

        self.predictor = SAM3Predictor(self.cfg)

    def _validate_config(self, cfg: SAM3PseudoLabelConfig) -> SAM3PseudoLabelConfig:
        if cfg.task not in {"detection", "segmentation"}:
            raise ValueError("task 只能是 detection / segmentation")
        if cfg.ls_image_mode not in {"source", "output"}:
            raise ValueError("ls_image_mode 只能是 source / output")
        if cfg.labelstudio_export_mode not in {"predictions", "annotations"}:
            raise ValueError("labelstudio_export_mode 只能是 predictions / annotations")
        if cfg.labelstudio_result_origin not in {"prediction", "manual"}:
            raise ValueError("labelstudio_result_origin 只能是 prediction / manual")
        if cfg.coco_file_name_mode not in {"name", "relative_to_ls_root", "absolute"}:
            raise ValueError("coco_file_name_mode 只能是 name / relative_to_ls_root / absolute")
        if not cfg.input:
            raise ValueError("input 不能为空")
        if not cfg.output:
            raise ValueError("output 不能为空")
        if not cfg.ls_local_root:
            raise ValueError("ls_local_root 不能为空；Label Studio local-files 需要它生成图片 URL")
        if not cfg.text_prompt:
            raise ValueError("text_prompt 不能为空；SAM3 需要文本提示")
        return cfg

    def run(self) -> None:
        images = load_images(self.cfg.input)
        if not images:
            raise RuntimeError(f"未找到图片: {self.cfg.input}")

        print(f"[INFO] task: {self.cfg.task}")
        print(f"[INFO] class_name(Label Studio label): {self.cfg.class_name}")
        print(f"[INFO] text_prompt(SAM3 prompt): {self.cfg.text_prompt}")
        print(f"[INFO] labelstudio_export_mode: {self.cfg.labelstudio_export_mode}")
        print(f"[INFO] total images: {len(images)}")
        for i, p in enumerate(images, start=1):
            print(f"[INFO] input[{i}]: {p}")

        tasks: list[dict[str, Any]] = []
        coco: dict[str, Any] = {
            "images": [],
            "annotations": [],
            "categories": [{"id": 1, "name": self.cfg.class_name, "supercategory": self.cfg.class_name}],
        }

        ann_id = 1
        for img_id, img_path in enumerate(images, start=1):
            image_task, image_coco, image_annotations, used_ann_count = self.process_one(
                img_id=img_id,
                ann_start_id=ann_id,
                img_path=img_path,
            )
            tasks.append(image_task)
            coco["images"].append(image_coco)
            coco["annotations"].extend(image_annotations)
            ann_id += used_ann_count

        with open(self.output_dir / "labelstudio.json", "w", encoding="utf-8") as f:
            json.dump(tasks, f, indent=2, ensure_ascii=False)

        with open(self.output_dir / "coco.json", "w", encoding="utf-8") as f:
            json.dump(coco, f, indent=2, ensure_ascii=False)

        print(f"[INFO] Done. Output at: {self.output_dir}")
        print(f"[INFO] Label Studio task file: {self.output_dir / 'labelstudio.json'}")
        print(f"[INFO] COCO file: {self.output_dir / 'coco.json'}")

    def process_one(self, img_id: int, ann_start_id: int, img_path: pathlib.Path) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], int]:
        print(f"[INFO] processing: {img_path}")

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] 无法读取图片，跳过: {img_path}")
            image_coco = {"id": img_id, "file_name": img_path.name, "width": 0, "height": 0}
            task = self._build_labelstudio_task(image_ref="", img_path=img_path, width=0, height=0, ls_results=[], valid_count=0)
            return task, image_coco, [], 0

        h, w = img.shape[:2]
        unique_stem = make_unique_stem(img_path)
        preview_img = img.copy()
        annotations: list[dict[str, Any]] = []
        ls_results: list[dict[str, Any]] = []

        raw_instances = self.predictor.predict(img, self.cfg.text_prompt)
        print(f"[INFO] SAM3 candidates: {len(raw_instances)}")

        valid_count = 0
        ann_id = ann_start_id
        for det_idx, raw in enumerate(raw_instances):
            bbox_xyxy = pad_bbox_xyxy(raw["bbox_xyxy"], int(self.cfg.bbox_padding), w, h)
            x1, y1, x2, y2 = bbox_xyxy
            bw, bh = x2 - x1, y2 - y1
            if bw < self.cfg.min_box_size or bh < self.cfg.min_box_size:
                continue
            if self.cfg.max_box_size and (bw > self.cfg.max_box_size or bh > self.cfg.max_box_size):
                continue

            score = float(raw.get("score", 1.0))
            mask = postprocess_mask(raw["mask"], bbox_xyxy, self.cfg)
            mask_area_pixels = int((mask > 0).sum())

            if self.cfg.task == "segmentation":
                if mask_area_pixels < self.cfg.min_mask_area:
                    continue
                if self.cfg.max_mask_area and mask_area_pixels > self.cfg.max_mask_area:
                    continue

                polygon = mask_to_polygon(mask, self.cfg.polygon_epsilon_ratio)
                if not polygon:
                    continue

                area = polygon_area(polygon)
                if area < float(self.cfg.min_mask_area):
                    continue

                if self.cfg.use_mask_bbox_for_segmentation:
                    bbox_xyxy = polygon_to_bbox_xyxy(polygon, w, h)

                if self.output_masks:
                    mask_path = self.mask_dir / f"{unique_stem}_{valid_count:03d}.png"
                    cv2.imwrite(str(mask_path), mask)

                preview_img = draw_mask_overlay(preview_img, mask, bbox_xyxy, f"{self.cfg.class_name} {score:.2f}")
            else:
                polygon = []
                bbox_xywh_tmp = bbox_xyxy_to_xywh(bbox_xyxy)
                area = float(bbox_xywh_tmp[2] * bbox_xywh_tmp[3])
                preview_img = draw_bbox(preview_img, bbox_xyxy, f"{self.cfg.class_name} {score:.2f}")

            if self.cfg.save_crops:
                crop = img[int(y1):int(y2), int(x1):int(x2)]
                if crop.size > 0:
                    cv2.imwrite(str(self.crop_dir / f"{unique_stem}_{valid_count:03d}.jpg"), crop)

            bbox_xywh = bbox_xyxy_to_xywh(bbox_xyxy)
            ls_results.append(
                {
                    "id": f"rect-{img_id}-{valid_count}",
                    "from_name": self.cfg.ls_rect_from_name,
                    "to_name": self.cfg.ls_to_name,
                    "type": "rectanglelabels",
                    "origin": self.cfg.labelstudio_result_origin,
                    "readonly": False,
                    "hidden": False,
                    "original_width": w,
                    "original_height": h,
                    "image_rotation": 0,
                    "score": score,
                    "value": {
                        "x": bbox_xywh[0] / w * 100.0,
                        "y": bbox_xywh[1] / h * 100.0,
                        "width": bbox_xywh[2] / w * 100.0,
                        "height": bbox_xywh[3] / h * 100.0,
                        "rotation": 0,
                        "rectanglelabels": [self.cfg.class_name],
                    },
                }
            )

            if self.cfg.task == "segmentation":
                ls_results.append(
                    {
                        "id": f"poly-{img_id}-{valid_count}",
                        "from_name": self.cfg.ls_poly_from_name,
                        "to_name": self.cfg.ls_to_name,
                        "type": "polygonlabels",
                        "origin": self.cfg.labelstudio_result_origin,
                        "readonly": False,
                        "hidden": False,
                        "original_width": w,
                        "original_height": h,
                        "image_rotation": 0,
                        "score": score,
                        "value": {
                            "points": [[float(px) / w * 100.0, float(py) / h * 100.0] for px, py in polygon],
                            "polygonlabels": [self.cfg.class_name],
                        },
                    }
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
            if self.cfg.task == "segmentation":
                coco_ann["segmentation"] = [np.asarray(polygon, dtype=np.float32).reshape(-1).tolist()]

            annotations.append(coco_ann)
            ann_id += 1
            valid_count += 1

        if valid_count == 0:
            print(f"[INFO] 后处理后无有效实例: {img_path}")

        if self.cfg.save_preview:
            cv2.imwrite(str(self.preview_dir / f"{unique_stem}.jpg"), preview_img)

        image_for_ls = img_path
        if self.ls_image_dir is not None:
            image_for_ls = export_image_for_ls(img_path, self.ls_image_dir)

        image_ref = build_ls_local_url(image_for_ls, pathlib.Path(self.cfg.ls_local_root).expanduser(), self.cfg.ls_path_prefix)
        image_coco = {"id": img_id, "file_name": coco_file_name(img_path, self.cfg), "width": w, "height": h}

        task = self._build_labelstudio_task(
            image_ref=image_ref,
            img_path=img_path,
            width=w,
            height=h,
            ls_results=ls_results,
            valid_count=valid_count,
        )
        return task, image_coco, annotations, valid_count

    def _build_labelstudio_task(self, image_ref: str, img_path: pathlib.Path, width: int, height: int, ls_results: list[dict[str, Any]], valid_count: int) -> dict[str, Any]:
        task: dict[str, Any] = {
            "data": {
                "image": image_ref,
                "source_path": image_ref,
                "file_name": img_path.name,
                "width": width,
                "height": height,
            }
        }

        if self.cfg.labelstudio_export_mode == "annotations":
            task["annotations"] = [
                {
                    "result": ls_results,
                    "was_cancelled": False,
                    "ground_truth": False,
                    "lead_time": 0,
                }
            ]
        else:
            task["predictions"] = [
                {
                    "model_version": f"sam3-{self.cfg.task}",
                    "score": 1.0 if valid_count > 0 else 0.0,
                    "result": ls_results,
                }
            ]

        return task


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SAM3 pseudo-label generator: COCO + Label Studio")
    parser.add_argument("--config", default=None, help="YAML 配置文件路径")
    parser.add_argument("--task", choices=["detection", "segmentation"], default=None)
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--ls_local_root", default=None)
    parser.add_argument("--ls_path_prefix", default=None)
    parser.add_argument("--ls_image_mode", choices=["source", "output"], default=None)
    parser.add_argument("--ls_to_name", default=None)
    parser.add_argument("--ls_rect_from_name", default=None)
    parser.add_argument("--ls_poly_from_name", default=None)
    parser.add_argument("--labelstudio_export_mode", choices=["predictions", "annotations"], default=None)
    parser.add_argument("--labelstudio_result_origin", choices=["prediction", "manual"], default=None)
    parser.add_argument("--class_name", default=None)
    parser.add_argument("--sam3_backend", choices=["auto", "official", "transformers"], default=None)
    parser.add_argument("--sam3_repo_dir", default=None)
    parser.add_argument("--sam3_checkpoint", default=None)
    parser.add_argument("--sam3_model", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--autocast_dtype", choices=["bfloat16", "float16", "float32", "none"], default=None)
    parser.add_argument("--text_prompt", default=None)
    parser.add_argument("--score_threshold", type=float, default=None)
    parser.add_argument("--mask_threshold", type=float, default=None)
    parser.add_argument("--min_box_size", type=int, default=None)
    parser.add_argument("--max_box_size", type=int, default=None)
    parser.add_argument("--min_mask_area", type=int, default=None)
    parser.add_argument("--max_mask_area", type=int, default=None)
    parser.add_argument("--open_ksize", type=int, default=None)
    parser.add_argument("--close_ksize", type=int, default=None)
    parser.add_argument("--bbox_padding", type=int, default=None)
    parser.add_argument("--polygon_epsilon_ratio", type=float, default=None)
    parser.add_argument("--clean_output", type=str2bool, default=None)
    parser.add_argument("--save_preview", type=str2bool, default=None)
    parser.add_argument("--save_masks", type=str2bool, default=None)
    parser.add_argument("--save_crops", type=str2bool, default=None)
    parser.add_argument("--restrict_mask_to_bbox", type=str2bool, default=None)
    parser.add_argument("--use_mask_bbox_for_segmentation", type=str2bool, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = load_config(args.config)
    cfg = apply_cli_overrides(cfg, args)
    pipeline = SAM3PseudoLabelPipeline(cfg)
    pipeline.run()
