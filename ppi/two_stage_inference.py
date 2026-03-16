"""Two-stage inference strategy for detecting both small and large objects.

This module implements the two-stage inference strategy described in the
DTONet paper, combining grid-based inference for small objects with
full-image inference for large objects.
"""

from typing import List, Dict, Any, Tuple, Optional, Callable
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

from .inference import PatchInference


class TwoStageInference:
    """Two-stage inference combining grid and full-image detection.

    This class implements the two-stage strategy described in the DTONet paper:
    1. Grid-based inference: Detect small objects by processing high-resolution patches
    2. Full-image inference: Detect large objects that span multiple grid cells

    The results from both stages are merged using NMS to produce the final detections.

    Attributes:
        model_path: Path to YOLO model weights.
        device: Device for inference.
        small_obj_threshold: Size threshold for small objects (in pixels).
        conf_small: Confidence threshold for grid stage.
        conf_large: Confidence threshold for full-image stage.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        small_obj_threshold: int = 100,
        conf_small: float = 0.25,
        conf_large: float = 0.5,
    ) -> None:
        """Initialize TwoStageInference.

        Args:
            model_path: Path to YOLO model weights.
            device: Device for inference ('cpu', 'cuda', etc.).
            small_obj_threshold: Pixel area threshold for small objects.
            conf_small: Confidence threshold for grid stage (small objects).
            conf_large: Confidence threshold for full-image stage (large objects).
        """
        self.model_path = model_path
        self.device = device
        self.small_obj_threshold = small_obj_threshold
        self.conf_small = conf_small
        self.conf_large = conf_large

        # Initialize inference engines
        self._inference = None  # Lazy initialization

    @property
    def inference(self) -> PatchInference:
        """Lazy initialization of inference engine."""
        if self._inference is None:
            self._inference = PatchInference(
                model_path=self.model_path,
                device=self.device,
            )
        return self._inference

    def predict(
        self,
        image: np.ndarray,
        patches: List[np.ndarray],
        patch_bboxes: List[Tuple[int, int, int, int]],
        progress_callback: Optional[Callable[[str, int, int], None]] = None,
    ) -> Dict[str, np.ndarray]:
        """Run two-stage inference on image.

        Args:
            image: Full original image (H, W, C).
            patches: List of image patches from slicer.
            patch_bboxes: List of patch bounding boxes (x1, y1, x2, y2).
            progress_callback: Callback(stage, current, total) for progress updates.

        Returns:
            Dictionary with merged detection results:
                - 'boxes': Array of shape (N, 4)
                - 'scores': Array of shape (N,)
                - 'classes': Array of shape (N,)
        """
        # Stage 1: Grid-based inference on patches
        if progress_callback:
            progress_callback("grid", 0, len(patches))

        grid_results = self._run_grid_stage(patches, patch_bboxes, progress_callback)

        # Stage 2: Full-image inference for large objects
        if progress_callback:
            progress_callback("full_image", 0, 1)

        full_results = self._run_full_image_stage(image)

        if progress_callback:
            progress_callback("full_image", 1, 1)

        # Merge results from both stages
        merged_results = self._merge_results(grid_results, full_results)

        return merged_results

    def _run_grid_stage(
        self,
        patches: List[np.ndarray],
        patch_bboxes: List[Tuple[int, int, int, int]],
        progress_callback: Optional[Callable[[str, int, int], None]] = None,
    ) -> Dict[str, np.ndarray]:
        """Run grid-based inference on patches for small objects.

        Args:
            patches: List of image patches.
            patch_bboxes: List of patch bounding boxes.
            progress_callback: Progress callback function.

        Returns:
            Detection results dictionary.
        """
        all_boxes = []
        all_scores = []
        all_classes = []

        for i, (patch, bbox) in enumerate(zip(patches, patch_bboxes)):
            # Run inference on patch
            results = self.inference.predict_single(patch, conf=self.conf_small)

            if results.boxes is None or len(results.boxes) == 0:
                continue

            # Get detections
            boxes = results.boxes.xyxy.cpu().numpy()
            scores = results.boxes.conf.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy()

            # Filter for small objects (area < threshold)
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            small_mask = areas < self.small_obj_threshold

            if not np.any(small_mask):
                continue

            # Transform coordinates to original image space
            offset_x, offset_y = bbox[0], bbox[1]
            boxes_small = boxes[small_mask]
            boxes_small[:, [0, 2]] += offset_x
            boxes_small[:, [1, 3]] += offset_y

            all_boxes.append(boxes_small)
            all_scores.append(scores[small_mask])
            all_classes.append(classes[small_mask])

            if progress_callback:
                progress_callback("grid", i + 1, len(patches))

        # Concatenate results
        if all_boxes:
            return {
                "boxes": np.concatenate(all_boxes, axis=0),
                "scores": np.concatenate(all_scores, axis=0),
                "classes": np.concatenate(all_classes, axis=0),
            }
        else:
            return {
                "boxes": np.empty((0, 4), dtype=np.float32),
                "scores": np.empty(0, dtype=np.float32),
                "classes": np.empty(0, dtype=np.int32),
            }

    def _run_full_image_stage(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """Run full-image inference for large objects.

        Args:
            image: Full original image.

        Returns:
            Detection results dictionary.
        """
        # Resize image to model input size (typically 640x640)
        # YOLO models usually handle this internally
        results = self.inference.predict_single(image, conf=self.conf_large)

        if results.boxes is None or len(results.boxes) == 0:
            return {
                "boxes": np.empty((0, 4), dtype=np.float32),
                "scores": np.empty(0, dtype=np.float32),
                "classes": np.empty(0, dtype=np.int32),
            }

        # Get detections
        boxes = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy()

        # Filter for large objects (area >= threshold)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        large_mask = areas >= self.small_obj_threshold

        if not np.any(large_mask):
            return {
                "boxes": np.empty((0, 4), dtype=np.float32),
                "scores": np.empty(0, dtype=np.float32),
                "classes": np.empty(0, dtype=np.int32),
            }

        return {
            "boxes": boxes[large_mask],
            "scores": scores[large_mask],
            "classes": classes[large_mask],
        }

    def _merge_results(
        self,
        grid_results: Dict[str, np.ndarray],
        full_results: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """Merge results from grid and full-image stages using NMS.

        Args:
            grid_results: Detections from grid stage (small objects).
            full_results: Detections from full-image stage (large objects).

        Returns:
            Merged detection results.
        """
        # Concatenate all detections
        all_boxes = []
        all_scores = []
        all_classes = []
        all_sources = []  # Track source (grid or full) for debugging

        if len(grid_results["boxes"]) > 0:
            all_boxes.append(grid_results["boxes"])
            all_scores.append(grid_results["scores"])
            all_classes.append(grid_results["classes"])
            all_sources.extend(["grid"] * len(grid_results["boxes"]))

        if len(full_results["boxes"]) > 0:
            all_boxes.append(full_results["boxes"])
            all_scores.append(full_results["scores"])
            all_classes.append(full_results["classes"])
            all_sources.extend(["full"] * len(full_results["boxes"]))

        if not all_boxes:
            return {
                "boxes": np.empty((0, 4), dtype=np.float32),
                "scores": np.empty(0, dtype=np.float32),
                "classes": np.empty(0, dtype=np.int32),
            }

        # Concatenate
        boxes = np.concatenate(all_boxes, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        classes = np.concatenate(all_classes, axis=0)

        # Apply NMS across all detections (class-aware)
        keep_indices = self._class_aware_nms(boxes, scores, classes, iou_threshold=0.5)

        return {
            "boxes": boxes[keep_indices],
            "scores": scores[keep_indices],
            "classes": classes[keep_indices],
        }

    def _class_aware_nms(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        classes: np.ndarray,
        iou_threshold: float = 0.5,
    ) -> np.ndarray:
        """Apply class-aware NMS.

        Args:
            boxes: Array of shape (N, 4) with [x1, y1, x2, y2].
            scores: Array of shape (N,) with confidence scores.
            classes: Array of shape (N,) with class IDs.
            iou_threshold: IoU threshold for NMS.

        Returns:
            Array of indices to keep.
        """
        if len(boxes) == 0:
            return np.array([], dtype=np.int32)

        # Process each class separately
        unique_classes = np.unique(classes)
        all_keep = []

        for cls in unique_classes:
            cls_mask = classes == cls
            cls_boxes = boxes[cls_mask]
            cls_scores = scores[cls_mask]
            cls_indices = np.where(cls_mask)[0]

            if len(cls_boxes) == 0:
                continue

            # Sort by score descending
            order = cls_scores.argsort()[::-1]
            keep = []

            while len(order) > 0:
                i = order[0]
                keep.append(cls_indices[i])

                if len(order) == 1:
                    break

                # Compute IoU with remaining boxes
                iou = self._compute_iou(cls_boxes[i], cls_boxes[order[1:]])

                # Keep boxes with IoU below threshold
                mask = iou < iou_threshold
                order = order[1:][mask]

            all_keep.extend(keep)

        return np.array(all_keep, dtype=np.int32)

    def _compute_iou(self, box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Compute IoU between one box and multiple boxes.

        Args:
            box: Single box [x1, y1, x2, y2].
            boxes: Multiple boxes (N, 4).

        Returns:
            Array of IoU values (N,).
        """
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])

        intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

        area1 = (box[2] - box[0]) * (box[3] - box[1])
        area2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

        union = area1 + area2 - intersection

        return np.where(union > 0, intersection / union, 0.0)
