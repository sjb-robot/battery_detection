from abc import ABC, abstractmethod
import os
import sys
from typing import Optional, Union, Sequence, Dict, Any, List
from numbers import Real, Integral
import numpy as np
import cv2
import time


class BaseComponent(ABC):
    def __init__(self):
        self._class_name = self.__class__.__name__
        self._params = {}
        self._viz_images = []

    def _update(self):
        """To be overridden by subclasses if needed."""
        pass

    def update(self, **new_params):
        updated = False
        for k, v in new_params.items():
            if k in self._params:
                if isinstance(self._params[k], np.ndarray):
                    if not np.array_equal(self._params[k], v):
                        self._params[k] = v
                        updated = True
                elif self._params[k] != v:
                    self._params[k] = v
                    updated = True
        if updated:
            self._update()

    def visualize(
            self,
            save: bool = False,
            path: Optional[str] = None,
            name: Optional[str] = None):
        # Validate input types
        if not isinstance(save, bool):
            raise TypeError(
                f"Type validation failed in {self._class_name}.visualize: "
                f"parameter 'save' expected bool, got {type(save).__name__}"
            )
        if not isinstance(path, (str, type(None))):
            raise TypeError(
                f"Type validation failed in {self._class_name}.visualize: "
                f"parameter 'path' expected Optional[str], got {type(path).__name__}"
            )
        if not isinstance(name, (str, type(None))):
            raise TypeError(
                f"Type validation failed in {self._class_name}.visualize: "
                f"parameter 'name' expected Optional[str], got {type(name).__name__}"
            )

        if not self._viz_images:
            print(
                f"[Warning] [{self._class_name}] No visualization images found.")
            return
        
        if save:
            path = self._resolve_path(path)
            os.makedirs(path, exist_ok=True)
            for img in self._viz_images:
                ts = time.strftime("%Y%m%d_%H%M%S")
                fname = f"{ts}_{self._class_name}.jpg"
                cv2.imwrite(os.path.join(path, fname), img)
                print(f"[{self._class_name}] Saved to {fname}")

        for img in self._viz_images:
            cv2.imshow("IMAGE", img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            continue

    def _resolve_path(self, path: Optional[str] = None):
        # Validate input type
        if not isinstance(path, (str, type(None))):
            raise TypeError(
                f"Type validation failed in {self._class_name}._resolve_path: "
                f"parameter 'path' expected Optional[str], got {type(path).__name__}"
            )
        if path is None:
            return os.path.join(
                os.path.abspath(
                    os.path.dirname(
                        sys.modules["__main__"].__file__)),
                "images")
        return path
    
    def _generate_annotation_dict(
            self,
            id: int,
            image_id: Optional[int] = None,
            category_id: Optional[int] = None,
            segmentation: Optional[Union[dict, Sequence]] = None,  # RLE dict or list-of-polygons
            area: Optional[float] = None,
            bbox: Optional[Union[np.ndarray, Sequence[Real]]] = None,  # [x,y,width,height]
            keypoints: Optional[Union[np.ndarray, Sequence[Real]]] = None,  # [x1,y1,v1,...]
            num_keypoints: Optional[int] = None,
            score: Optional[float] = None,
            *,  # next parameters are our extension of COCO so not always present
            description: Optional[str] = None,
            oriented_bbox: Optional[Union[np.ndarray, Sequence[Real]]] = None,  # [cx, cy, w, h, angle]
            circle_center: Optional[Union[np.ndarray, Sequence[Real]]] = None,  # [cx, cy]
            circle_radius: Optional[Real] = None,  # scalar
            ellipse_center: Optional[Union[np.ndarray, Sequence[Real]]] = None,  # [cx, cy]
            ellipse_semi_major_axis: Optional[Real] = None,  # a
            ellipse_semi_minor_axis: Optional[Real] = None,  # b
            ellipse_orientation: Optional[Real] = None,  # radians
            line_rho: Optional[Real] = None,
            line_theta: Optional[Real] = None,
            contour_points: Optional[Union[np.ndarray, Sequence[Real], Sequence[Sequence[Real]]]] = None,  # [[x,y], ...] or flat [x1,y1,...]
    ) -> Dict[str, Any]:
        """
            Build a COCO-like annotation dictionary with optional extension fields.

            This function always includes the standard COCO keys:
                id, image_id, category_id, segmentation, area, bbox, keypoints,
                num_keypoints, score

            Standard COCO fields are filled with `None` when not provided. Extension
            fields (description/oriented_bbox/circle/ellipse/line) are only added when
            their required inputs are present.

            Parameters
            ----------
            id:
                Annotation id (required).
            image_id:
                Image id (optional). If provided, must be int.
            category_id:
                Category id (optional). If provided, must be int.
            segmentation:
                Either an RLE dict (COCO-style, typically with keys like "counts" and "size")
                or a polygon representation (list of polygons, where each polygon is a list of
                numbers [x1,y1,x2,y2,...]). This function does basic shape/type checks.
            area:
                Area value (optional). Must be real number if provided.
            bbox:
                COCO bbox [x, y, width, height]. Accepts numpy array or sequence of 4 real
                numbers.
            keypoints:
                COCO keypoints flat list [x1,y1,v1, x2,y2,v2, ...]. Length must be a multiple
                of 3. Accepts numpy array or sequence of real numbers.
            num_keypoints:
                If keypoints is provided, this must either be None (computed) or match
                len(keypoints)/3 exactly.
            score:
                Confidence score (optional). Must be real number if provided.

            Extension fields
            ----------------
            description:
                Optional text description.
            oriented_bbox:
                Rotated bbox [cx, cy, w, h, angle]. Must be length 5 reals.
            circle_center + circle_radius:
                Center [cx, cy] and radius (scalar). If both provided, adds:
                    "circle": {"center": [cx,cy], "radius": r}
            ellipse_center + ellipse_semi_major_axis + ellipse_semi_minor_axis (+ ellipse_orientation):
                If required parts provided, adds:
                    "ellipse": {"center": [cx,cy], "semi_major_axis": a, "semi_minor_axis": b,
                                "orientation": <float or None>}
            line_rho + line_theta:
                If both provided, adds:
                    "line": {"rho": rho, "theta": theta}

            Returns
            -------
            dict
                A JSON-serializable annotation dictionary (numpy arrays normalized to lists).

            Raises
            ------
            TypeError / ValueError
                If inputs have incorrect types or invalid shapes/lengths.
        """
        def _require_int(name: str, value: Any) -> int:
            # bool is a subclass of int; disallow it explicitly
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            return int(value)

        def _require_real(name: str, value: Any) -> float:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
            return float(value)

        def _to_list_of_reals(name: str, value: Union[np.ndarray, Sequence], length: Optional[int] = None) -> List[float]:
            if isinstance(value, np.ndarray):
                value_list = value.reshape(-1).tolist()
            else:
                if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
                    raise TypeError(f"{name} must be a sequence of numbers, got {type(value).__name__}")
                value_list = list(value)

            if length is not None and len(value_list) != length:
                raise ValueError(f"{name} must have length {length}, got {len(value_list)}")

            out: List[float] = []
            for i, v in enumerate(value_list):
                try:
                    out.append(_require_real(f"{name}[{i}]", v))
                except TypeError as e:
                    raise TypeError(str(e)) from None
            return out

        # ---- Required field checks ----
        ann_id = _require_int("id", id)

        img_id: Optional[int]
        if image_id is None:
            img_id = None
        else:
            img_id = _require_int("image_id", image_id)

        cat_id: Optional[int]
        if category_id is None:
            cat_id = None
        else:
            cat_id = _require_int("category_id", category_id)

        annotation: Dict[str, Any] = {
            "id": ann_id,
            "image_id": img_id,
            "category_id": cat_id,
            "segmentation": None,
            "area": None,
            "bbox": None,
        }

        # ---- Standard COCO optional fields ----
        # TODO test this
        if segmentation is not None:
            # Accept dict (RLE) or sequence (polygons).
            if isinstance(segmentation, dict):
                annotation["segmentation"] = segmentation
            elif isinstance(segmentation, Sequence) and not isinstance(segmentation, (str, bytes, bytearray)):
                # Basic polygon validation: list of polygons; polygon is list of reals with even length >= 6.
                seg_list = list(segmentation)
                if len(seg_list) == 0:
                    raise ValueError("segmentation polygon list cannot be empty")
                normalized_polys = []
                for pi, poly in enumerate(seg_list):
                    poly_list = _to_list_of_reals(f"segmentation[{pi}]", poly)
                    if len(poly_list) < 6 or (len(poly_list) % 2) != 0:
                        raise ValueError(
                            f"segmentation[{pi}] must have even length >= 6 (x,y pairs), got {len(poly_list)}"
                        )
                    normalized_polys.append(poly_list)
                annotation["segmentation"] = normalized_polys
            else:
                raise TypeError("segmentation must be a dict (RLE) or a sequence (polygons)")

        if bbox is not None:
            bbox_list = _to_list_of_reals("bbox", bbox, length=4)
            annotation["bbox"] = bbox_list

        if area is not None:
            annotation["area"] = _require_real("area", area)

        if keypoints is not None:
            kp_list = _to_list_of_reals("keypoints", keypoints)
            if (len(kp_list) % 3) != 0:
                raise ValueError(f"keypoints length must be a multiple of 3, got {len(kp_list)}")
            computed_nk = len(kp_list) // 3

            if num_keypoints is None:
                nk = computed_nk
            else:
                nk = _require_int("num_keypoints", num_keypoints)
                if nk != computed_nk:
                    raise ValueError(
                        f"num_keypoints ({nk}) does not match len(keypoints)//3 ({computed_nk})"
                    )

            annotation["keypoints"] = kp_list
            annotation["num_keypoints"] = nk

        if score is not None:
            annotation["score"] = _require_real("score", score)

        # ---- Extension fields ----
        if description is not None:
            if not isinstance(description, str):
                raise TypeError(f"description must be str, got {type(description).__name__}")
            annotation["description"] = description

        if oriented_bbox is not None:
            obb_list = _to_list_of_reals("oriented_bbox", oriented_bbox, length=5)
            annotation["oriented_bbox"] = obb_list

        if (circle_center is None) ^ (circle_radius is None):
            raise ValueError("circle_center and circle_radius must either both be provided or both be None")
        if circle_center is not None and circle_radius is not None:
            center = _to_list_of_reals("circle_center", circle_center, length=2)
            r = _require_real("circle_radius", circle_radius)
            if r < 0:
                raise ValueError("circle_radius must be non-negative")
            annotation["geometry_shape"] = "circle"
            annotation["geometry"] =  {"center": center, "radius": r}

        # Ellipse: require center + a + b; orientation optional
        required_ellipse = [ellipse_center, ellipse_semi_major_axis, ellipse_semi_minor_axis]
        if any(v is not None for v in required_ellipse) and not all(v is not None for v in required_ellipse):
            raise ValueError(
                "ellipse_center, ellipse_semi_major_axis, and ellipse_semi_minor_axis must all be provided together"
            )
        if ellipse_center is not None:
            center = _to_list_of_reals("ellipse_center", ellipse_center, length=2)
            a = _require_real("ellipse_semi_major_axis", ellipse_semi_major_axis)
            b = _require_real("ellipse_semi_minor_axis", ellipse_semi_minor_axis)
            if a < 0 or b < 0:
                raise ValueError("ellipse semi-axis lengths must be non-negative")
            orientation = None if ellipse_orientation is None else _require_real(
                "ellipse_orientation", ellipse_orientation)
            annotation["geometry_shape"] = "ellipse"
            annotation["geometry"] ={
                "center": center,
                "axes": [a, b],
                "angle": orientation,
            }

        if (line_rho is None) ^ (line_theta is None):
            raise ValueError("line_rho and line_theta must either both be provided or both be None")
        if line_rho is not None and line_theta is not None:
            rho = _require_real("line_rho", line_rho)
            theta = _require_real("line_theta", line_theta)
            annotation["geometry_shape"] = "line"
            annotation["geometry"] = {"rho": rho, "theta": theta}
        if contour_points is not None:
            def _normalize_contour_points(value: Union[np.ndarray, Sequence]) -> List[List[float]]:
                if isinstance(value, np.ndarray):
                    value_list = value.tolist()
                else:
                    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
                        raise TypeError(
                            f"contour_points must be a sequence or numpy array, got {type(value).__name__}")
                    value_list = list(value)

                if len(value_list) == 0:
                    raise ValueError("contour_points cannot be empty")

                # Flat list of numbers -> convert to list of [x, y] pairs
                if all(isinstance(v, Real) and not isinstance(v, bool) for v in value_list):
                    if (len(value_list) % 2) != 0:
                        raise ValueError(
                            f"contour_points length must be a multiple of 2, got {len(value_list)}")
                    pairs: List[List[float]] = []
                    for i in range(0, len(value_list), 2):
                        x = _require_real(f"contour_points[{i}]", value_list[i])
                        y = _require_real(f"contour_points[{i + 1}]", value_list[i + 1])
                        pairs.append([x, y])
                    return pairs

                # Nested list/array of points -> validate each [x, y]
                points: List[List[float]] = []
                for i, pt in enumerate(value_list):
                    if isinstance(pt, np.ndarray):
                        pt_list = pt.tolist()
                    else:
                        if not isinstance(pt, Sequence) or isinstance(pt, (str, bytes, bytearray)):
                            raise TypeError(
                                f"contour_points[{i}] must be a sequence, got {type(pt).__name__}")
                        pt_list = list(pt)
                    if len(pt_list) != 2:
                        raise ValueError(
                            f"contour_points[{i}] must have length 2, got {len(pt_list)}")
                    x = _require_real(f"contour_points[{i}][0]", pt_list[0])
                    y = _require_real(f"contour_points[{i}][1]", pt_list[1])
                    points.append([x, y])
                return points

            cp_list = _normalize_contour_points(contour_points)
            annotation["geometry_shape"] = "contour"
            annotation["geometry"] = {"points": cp_list}

        return annotation


class BaseObjectDetector(BaseComponent):
    def __init__(self):
        super().__init__()
        self._objects = None

    def execute(self, image: np.ndarray):
        # Validate input type
        if not isinstance(image, np.ndarray):
            raise TypeError(
                f"Type validation failed in {self._class_name}.execute: "
                f"parameter 'image' expected np.ndarray, got {type(image).__name__}"
            )

        raise NotImplementedError(
            f"[{self._class_name}] Subclasses should implement this method.")

    def get_result(self):
        if self._objects is not None:
            return self._objects
        print(
            f"[Warning] [{self._class_name}] No detected objects available. Please run execute() first.")
        return None


class BaseSegmentation(BaseComponent):
    def __init__(self):
        super().__init__()
        self._mask = None

    @abstractmethod
    def execute(self, image: np.ndarray) -> np.ndarray:
        # Validate input type
        if not isinstance(image, np.ndarray):
            raise TypeError(
                f"Type validation failed in {self._class_name}.execute: "
                f"parameter 'image' expected np.ndarray, got "
                f"{type(image).__name__}"
            )
        pass