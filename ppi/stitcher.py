"""Stitcher module for combining detection results from patches.

This module combines detection results from multiple overlapping patches
back into a single unified result.
"""

from typing import List, Tuple, Dict, Any
import numpy as np


class ResultStitcher:
    """Stitch detection results from multiple patches.

    Attributes:
        overlap_threshold: Minimum overlap ratio to merge duplicate detections.
    """

    def __init__(self, overlap_threshold: float = 0.5, overlap_weight: float = 0.7) -> None:
        """Initialize the ResultStitcher.

        Args:
            overlap_threshold: IoU threshold for merging overlapping detections.
            overlap_weight: Weight factor for detections in overlapping regions (0.0-1.0).
                Higher values give more confidence to overlapping detections.
        """
        self.overlap_threshold = overlap_threshold
        self.overlap_weight = overlap_weight

    def stitch(
        self, results: List[Any], bboxes: List[Tuple[int, int, int, int]]
    ) -> List[Dict[str, Any]]:
        """Stitch detection results from multiple patches.

        Args:
            results: List of detection results from each patch.
            bboxes: List of bounding boxes (x1, y1, x2, y2) for each patch.

        Returns:
            List of stitched detections with global coordinates.
        """
        all_detections: List[Dict[str, Any]] = []

        for result, bbox in zip(results, bboxes):
            offset_x, offset_y = bbox[0], bbox[1]

            if result.boxes is None or len(result.boxes) == 0:
                continue

            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()

            for box, score, cls in zip(boxes, scores, classes):
                detection = {
                    "bbox": [
                        float(box[0] + offset_x),
                        float(box[1] + offset_y),
                        float(box[2] + offset_x),
                        float(box[3] + offset_y),
                    ],
                    "score": float(score),
                    "class": int(cls),
                }
                all_detections.append(detection)

        # Weight detections based on overlap region
        weighted_detections = self._weight_overlap_detections(all_detections, bboxes)
        # Non-maximum suppression on merged detections
        return self._nms(weighted_detections)

    def _nms(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Apply non-maximum suppression to remove duplicate detections.

        Args:
            detections: List of detection dictionaries.

        Returns:
            List of filtered detections after NMS.
        """
        if not detections:
            return []

        boxes = np.array([d["bbox"] for d in detections])
        scores = np.array([d["score"] for d in detections])

        # Sort by score
        order = scores.argsort()[::-1]

        keep: List[int] = []
        while order.size > 0:
            i = order[0]
            keep.append(i)

            if order.size == 1:
                break

            # Compute IoU
            iou = self._compute_iou(boxes[i], boxes[order[1:]])

            # Keep boxes with IoU below threshold
            order = order[1:][iou < self.overlap_threshold]

        return [detections[i] for i in keep]

    def _compute_iou(self, box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Compute IoU between one box and an array of boxes.

        Args:
            box: Single box [x1, y1, x2, y2].
            boxes: Array of boxes (N, 4).

        Returns:
            Array of IoU values.
        """
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])

        intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

        area1 = (box[2] - box[0]) * (box[3] - box[1])
        area2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

        union = area1 + area2 - intersection


    def _weight_overlap_detections(
        self, detections: List[Dict[str, Any]], patch_bboxes: List[Tuple[int, int, int, int]]
    ) -> List[Dict[str, Any]]:
        """Apply confidence weighting to detections in overlapping regions.

        Detections that appear in multiple overlapping patches get higher confidence.

        Args:
            detections: List of all detections with global coordinates.
            patch_bboxes: List of patch bounding boxes.

        Returns:
            List of detections with weighted confidence scores.
        """
        if not detections:
            return []

        # Group detections by their spatial location
        weighted = []
        for det in detections:
            bbox = det["bbox"]
            score = det["score"]
            
            # Count how many patches contain this detection
            patch_count = 0
            for patch_bbox in patch_bboxes:
                px1, py1, px2, py2 = patch_bbox
                # Check if detection center is inside the patch
                cx = (bbox[0] + bbox[2]) / 2
                cy = (bbox[1] + bbox[3]) / 2
                if px1 <= cx <= px2 and py1 <= cy <= py2:
                    patch_count += 1
            
            # Apply weight: if appears in multiple patches, increase confidence
            if patch_count > 1:
                # Weight = original_score * (1 + (patch_count - 1) * overlap_weight)
                weighted_score = score * (1 + (patch_count - 1) * self.overlap_weight)
                weighted_score = min(weighted_score, 1.0)  # Cap at 1.0
                det["score"] = weighted_score
            
            weighted.append(det)
        
        return weighted


class CoordinateStitcher:
    """Stitch detection coordinates from patches back to original image space.

    Transforms detection coordinates from patch-local coordinates to original
    image coordinates using patch grid position and overlap information.

    Attributes:
        patch_size: Size of each patch (assumes square if int).
        overlap: Number of overlapping pixels between adjacent patches.
    """

    def __init__(self, patch_size: int, overlap: int) -> None:
        """Initialize the CoordinateStitcher.

        Args:
            patch_size: Size of each patch (width and height).
            overlap: Number of overlapping pixels between adjacent patches.

        Raises:
            ValueError: If patch_size <= 0 or overlap < 0 or overlap >= patch_size.
        """
        if patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {patch_size}")
        if overlap < 0:
            raise ValueError(f"overlap must be non-negative, got {overlap}")
        if overlap >= patch_size:
            raise ValueError(
                f"overlap ({overlap}) must be less than patch_size ({patch_size})"
            )
        self.patch_size = patch_size
        self.overlap = overlap
        self.stride = patch_size - overlap

    def stitch(
        self,
        patch_results: List[Dict[str, Any]],
        patch_positions: List[Tuple[int, int]],
    ) -> Dict[str, np.ndarray]:
        """Transform and merge detection results from multiple patches.

        Args:
            patch_results: List of detection results from each patch.
                             Each dict should contain:
                               - 'boxes': np.ndarray of shape (N, 4) with [x1, y1, x2, y2]
                               - 'scores': np.ndarray of shape (N,)
                               - 'classes': np.ndarray of shape (N,)
            patch_positions: List of (col, row) grid positions for each patch.

        Returns:
            Dict containing:
              - 'boxes': np.ndarray of shape (M, 4)
              - 'scores': np.ndarray of shape (M,)
              - 'classes': np.ndarray of shape (M,)

        Raises:
            ValueError: If patch_results and patch_positions have different lengths.
        """
        if len(patch_results) != len(patch_positions):
            raise ValueError(
                f"patch_results ({len(patch_results)}) and patch_positions "
                f"({len(patch_positions)}) must have same length"
            )

        # Handle empty input
        if not patch_results:
            return {
                "boxes": np.empty((0, 4), dtype=np.float32),
                "scores": np.empty(0, dtype=np.float32),
                "classes": np.empty(0, dtype=np.int64),
            }

        all_boxes: List[np.ndarray] = []
        all_scores: List[np.ndarray] = []
        all_classes: List[np.ndarray] = []

        for result, (col, row) in zip(patch_results, patch_positions):
            # Compute offset for this patch in original image coordinates
            offset_x, offset_y = self._transform_coordinates(col, row)

            # Skip empty results
            if result.get("boxes") is None or len(result["boxes"]) == 0:
                continue

            boxes = result["boxes"]
            scores = result["scores"]
            classes = result["classes"]

            # Transform box coordinates from patch-local to original image space
            global_boxes = boxes.copy()
            global_boxes[:, 0] = boxes[:, 0] + offset_x  # x1
            global_boxes[:, 1] = boxes[:, 1] + offset_y  # y1
            global_boxes[:, 2] = boxes[:, 2] + offset_x  # x2
            global_boxes[:, 3] = boxes[:, 3] + offset_y  # y2

            all_boxes.append(global_boxes)
            all_scores.append(scores)
            all_classes.append(classes)

        # Concatenate all results
        if not all_boxes:
            return {
                "boxes": np.empty((0, 4), dtype=np.float32),
                "scores": np.empty(0, dtype=np.float32),
                "classes": np.empty(0, dtype=np.int64),
            }

        return {
            "boxes": np.concatenate(all_boxes, axis=0),
            "scores": np.concatenate(all_scores, axis=0),
            "classes": np.concatenate(all_classes, axis=0),
        }

    def _transform_coordinates(
        self, col: int, row: int
    ) -> Tuple[int, int]:
        """Transform patch grid position to image space offset.

        Args:
            col: Column position in patch grid (0-indexed).
            row: Row position in patch grid (0-indexed).

        Returns:
            Tuple of (offset_x, offset_y) in original image coordinates.

        Raises:
            ValueError: If row or col is negative.
        """
        if row < 0:
            raise ValueError(f"row must be non-negative, got {row}")
        if col < 0:
            raise ValueError(f"col must be non-negative, got {col}")

        offset_x = col * self.stride
        offset_y = row * self.stride
        return (offset_x, offset_y)
