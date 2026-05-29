from __future__ import annotations

import argparse
import json
import pathlib
from copy import deepcopy
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any

import yaml

from zaiban_detection.utils.io import collect_input_images, load_image_bgr, resolve_output_image_path
from zaiban_detection.utils.timing import print_ascii_table, print_timing_summary, summarize_timing


@dataclass
class RFDETRInferenceConfig:
    """RF-DETR 测试脚本配置。"""

    backend: str = "pth"
    task: str = "detection"
    model_path: str = ""
    image: str = ""
    size: str = "small"
    threshold: float = 0.5
    input_shape: list[int] | None = None
    num_select: int | None = None

    warmup_runs: int = 5
    num_runs: int = 20
    skip_first_n: int = 1
    print_per_run: bool = False
    optimize: bool = False

    device: str = "cuda:0"
    providers: list[str] | None = None
    verbose: bool = False

    output_image: str = "tests/output/rfdetr_inference"
    output_json: str = ""
    save_visualization: bool = True


def _defaults() -> dict[str, Any]:
    return asdict(RFDETRInferenceConfig())


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并配置，版本配置优先级高于 common。"""
    out = deepcopy(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def normalize_legacy_keys(data: dict[str, Any]) -> dict[str, Any]:
    """兼容旧测试脚本的 checkpoint / onnx_model / trt_engine 字段。"""
    out = dict(data)
    for key, backend in (("checkpoint", "pth"), ("onnx_model", "onnx"), ("trt_engine", "trt")):
        if out.get(key):
            out["model_path"] = out[key]
            if not data.get("backend"):
                out["backend"] = backend
            break
    for key in ("checkpoint", "onnx_model", "trt_engine"):
        out.pop(key, None)
    return out


def load_yaml_config(config_path: str | None, version: str | None) -> tuple[dict[str, Any], str | None]:
    """读取 flat YAML 或 common + versions YAML。"""
    if not config_path:
        return {}, None

    path = pathlib.Path(config_path).expanduser()
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if "versions" in raw:
        versions = raw.get("versions") or {}
        if not isinstance(versions, dict) or not versions:
            raise ValueError("versions 必须是非空 mapping")
        selected = version or raw.get("active_version") or raw.get("default_version") or next(iter(versions))
        if selected not in versions:
            raise ValueError(f"未知 version: {selected}; 可选: {', '.join(versions)}")
        common = raw.get("common") or {}
        return deep_merge(common, versions[selected] or {}), selected

    return dict(raw), version


def make_config(config_path: str | None, version: str | None, overrides: dict[str, Any]) -> tuple[RFDETRInferenceConfig, str | None]:
    """合并默认值、YAML 和命令行覆盖。"""
    yaml_cfg, selected = load_yaml_config(config_path, version)
    merged = deep_merge(_defaults(), normalize_legacy_keys(yaml_cfg))
    for key, value in normalize_legacy_keys(overrides).items():
        if value is not None:
            merged[key] = value

    valid = set(RFDETRInferenceConfig.__dataclass_fields__)
    unknown = sorted(set(merged) - valid)
    if unknown:
        raise ValueError(f"配置中存在未知字段: {unknown}")

    cfg = RFDETRInferenceConfig(**merged)
    validate_config(cfg)
    return cfg, selected


def validate_config(cfg: RFDETRInferenceConfig) -> None:
    """集中校验配置，尽量在加载模型前暴露问题。"""
    if cfg.backend not in {"pth", "onnx", "trt"}:
        raise ValueError("backend 只能是 pth / onnx / trt")
    if cfg.task not in {"detection", "segmentation"}:
        raise ValueError("task 只能是 detection / segmentation")
    if cfg.size not in {"nano", "small", "medium", "large"}:
        raise ValueError("size 只能是 nano / small / medium / large")
    if not cfg.image:
        raise ValueError("image 不能为空")
    if cfg.backend != "pth" and not cfg.model_path:
        raise ValueError("ONNX/TRT backend 必须提供 model_path")
    if cfg.warmup_runs < 0:
        raise ValueError("warmup_runs 必须 >= 0")
    if cfg.num_runs <= 0:
        raise ValueError("num_runs 必须 > 0")
    if cfg.skip_first_n < 0:
        raise ValueError("skip_first_n 必须 >= 0")


class RFDETRInferencePipeline:
    """统一 RF-DETR PTH / ONNX / TensorRT 推理和计时流程。"""

    def __init__(self, cfg: RFDETRInferenceConfig, selected_version: str | None = None):
        self.cfg = cfg
        self.selected_version = selected_version
        self.input_shape = self._parse_input_shape(cfg.input_shape)
        self.detector = self._build_detector()

    def _parse_input_shape(self, value: list[int] | None) -> tuple[int, int] | None:
        if value is None:
            return None
        if len(value) != 2:
            raise ValueError("input_shape 必须是 [H, W]")
        return int(value[0]), int(value[1])

    def _build_detector(self):
        from zaiban_detection.detectors.rfdetr import RFDETRInferenceDetector

        return RFDETRInferenceDetector(
            model_path=self.cfg.model_path,
            backend=self.cfg.backend,
            task=self.cfg.task,
            size=self.cfg.size,
            threshold=self.cfg.threshold,
            input_shape=self.input_shape,
            num_select=self.cfg.num_select,
            optimize=self.cfg.optimize,
            device=self.cfg.device,
            providers=self.cfg.providers,
            verbose=self.cfg.verbose,
        )

    def run(self) -> None:
        images = collect_input_images(self.cfg.image)
        if not images:
            raise RuntimeError(f"未找到有效图片: {self.cfg.image}")

        print("[INFO] RF-DETR unified inference test")
        print(f"[INFO] selected_version: {self.selected_version}")
        print(f"[INFO] backend: {self.cfg.backend}")
        print(f"[INFO] task: {self.cfg.task}")
        print(f"[INFO] model_path: {self.cfg.model_path or '<default pth weights>'}")
        print(f"[INFO] input: {self.cfg.image}")
        print(f"[INFO] image_count: {len(images)}")
        print(f"[INFO] input_shape: {self.input_shape}")

        try:
            import torch

            if torch.cuda.is_available():
                print(f"[INFO] gpu: {torch.cuda.get_device_name(0)}")
        except Exception:
            pass

        all_inference_ms: list[float] = []
        all_total_ms: list[float] = []
        summaries: list[dict[str, Any]] = []

        for image_index, image_path in enumerate(images, start=1):
            summary = self._run_one(image_index, len(images), image_path)
            summaries.append(summary)
            all_inference_ms.extend(summary["inference_times_ms"])
            all_total_ms.extend(summary["total_times_ms"])

        global_inference_stats = summarize_timing(all_inference_ms, self.cfg.skip_first_n)
        global_total_stats = summarize_timing(all_total_ms, self.cfg.skip_first_n)
        print_timing_summary("[TIMING][INFERENCE][GLOBAL]", global_inference_stats)
        print_timing_summary("[TIMING][TOTAL][GLOBAL]", global_total_stats)

        if self.cfg.output_json:
            output_json = pathlib.Path(self.cfg.output_json).expanduser()
            output_json.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "config": asdict(self.cfg),
                "selected_version": self.selected_version,
                "global_inference": global_inference_stats,
                "global_total": global_total_stats,
                "images": summaries,
            }
            output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[INFO] saved json: {output_json}")

    def _run_one(self, image_index: int, image_count: int, image_path: pathlib.Path) -> dict[str, Any]:
        print(f"\n[INFO] [{image_index}/{image_count}] image: {image_path}")
        image_bgr = load_image_bgr(image_path)

        for _ in range(self.cfg.warmup_runs):
            _ = self.detector.predict_result(image_bgr)

        inference_times: list[float] = []
        total_times: list[float] = []
        last_result = None
        for _ in range(self.cfg.num_runs):
            outer_start = perf_counter()
            result = self.detector.predict_result(image_bgr)
            outer_total_ms = (perf_counter() - outer_start) * 1000.0
            inference_times.append(float(result.inference_ms))
            total_times.append(float(result.total_ms or outer_total_ms))
            last_result = result

        inference_stats = summarize_timing(inference_times, self.cfg.skip_first_n)
        total_stats = summarize_timing(total_times, self.cfg.skip_first_n)
        print_timing_summary("[TIMING][INFERENCE][PER-IMAGE]", inference_stats)
        print_timing_summary("[TIMING][TOTAL][PER-IMAGE]", total_stats)

        output_image_path = None
        if self.cfg.save_visualization and last_result is not None and last_result.visualization is not None:
            output_image_path = resolve_output_image_path(
                self.cfg.output_image,
                source_image=image_path,
                multiple=image_count > 1,
            )
            output_image_path.parent.mkdir(parents=True, exist_ok=True)
            self.detector.save_visualization(last_result, output_image_path)
            print(f"[INFO] saved image: {output_image_path}")

        if last_result is not None:
            print(f"[INFO] detections: {last_result.num_detections}")
            print(f"[INFO] preprocess_ms: {last_result.preprocess_ms:.4f}")
            print(f"[INFO] postprocess_ms: {last_result.postprocess_ms:.4f}")
            if last_result.max_sigmoid_score is not None:
                print(f"[INFO] max_sigmoid_score: {last_result.max_sigmoid_score:.4f}")

        if self.cfg.print_per_run:
            rows = [
                [str(index), f"{inference_times[index]:.4f}", f"{total_times[index]:.4f}"]
                for index in range(len(inference_times))
            ]
            print_ascii_table("[TIMING] per-run latency", ["run_idx", "inference_ms", "total_ms"], rows)

        return {
            "image": str(image_path),
            "output_image": str(output_image_path) if output_image_path else None,
            "detections": int(last_result.num_detections) if last_result is not None else 0,
            "inference_times_ms": inference_times,
            "total_times_ms": total_times,
            "inference_stats": inference_stats,
            "total_stats": total_stats,
        }


def _arg_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in {"1", "true", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"无法解析布尔值: {value}")


def build_arg_parser() -> argparse.ArgumentParser:
    """构建命令行参数；默认读取统一版本化 YAML。"""
    parser = argparse.ArgumentParser(description="统一 RF-DETR PTH/ONNX/TRT 推理计时脚本")
    parser.add_argument("--config", "--cfg", default="configs/inference/rfdetr_inference.yaml", help="YAML 配置文件")
    parser.add_argument("--version", default=None, help="选择 YAML 中 versions.<name>")

    parser.add_argument("--backend", choices=["pth", "onnx", "trt"], default=None, help="模型 backend")
    parser.add_argument("--task", choices=["detection", "segmentation"], default=None, help="检测或分割任务")
    parser.add_argument("--model_path", default=None, help="模型路径：.pth / .onnx / .engine")
    parser.add_argument("--checkpoint", default=None, help="兼容旧 PTH 参数名")
    parser.add_argument("--onnx_model", default=None, help="兼容旧 ONNX 参数名")
    parser.add_argument("--trt_engine", default=None, help="兼容旧 TRT 参数名")
    parser.add_argument("--image", default=None, help="输入路径：单图、目录或 txt 清单")
    parser.add_argument("--size", choices=["nano", "small", "medium", "large"], default=None, help="PTH 模型尺寸")
    parser.add_argument("--threshold", type=float, default=None, help="置信度阈值")
    parser.add_argument("--input_shape", type=int, nargs=2, default=None, help="输入分辨率 H W")
    parser.add_argument("--num_select", type=int, default=None, help="ONNX/TRT top-k 候选数量")

    parser.add_argument("--warmup_runs", type=int, default=None, help="正式计时前 warmup 次数")
    parser.add_argument("--num_runs", type=int, default=None, help="正式计时次数")
    parser.add_argument("--skip_first_n", type=int, default=None, help="稳定统计时忽略前 N 次")
    parser.add_argument("--print_per_run", type=_arg_bool, nargs="?", const=True, default=None, help="是否打印每次耗时")
    parser.add_argument("--optimize", type=_arg_bool, nargs="?", const=True, default=None, help="PTH backend 是否优化模型")

    parser.add_argument("--device", default=None, help="TensorRT CUDA device")
    parser.add_argument("--provider", action="append", dest="providers", default=None, help="ONNXRuntime provider，可重复传入")
    parser.add_argument("--verbose", type=_arg_bool, nargs="?", const=True, default=None, help="TensorRT verbose logger")
    parser.add_argument("--output_image", default=None, help="可视化图片输出路径或目录")
    parser.add_argument("--output_json", default=None, help="耗时统计 JSON 输出路径")
    parser.add_argument("--save_visualization", type=_arg_bool, nargs="?", const=True, default=None, help="是否保存可视化图")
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
    if args.backend is None:
        if args.onnx_model is not None:
            overrides["backend"] = "onnx"
        elif args.trt_engine is not None:
            overrides["backend"] = "trt"
        elif args.checkpoint is not None:
            overrides["backend"] = "pth"

    cfg, selected = make_config(args.config, args.version, overrides)
    RFDETRInferencePipeline(cfg, selected).run()
