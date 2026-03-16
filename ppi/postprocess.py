"""Post-processing module for detection results.

This module provides additional post-processing functionality for
detection results such as filtering and refinement.
"""

from typing import List, Dict, Any, Optional
import numpy as np


class PostProcessor:
    """Post-process detection results.

    Attributes:
        min_area: Minimum bounding box area to keep.
        max_area: Maximum bounding box area to keep.
    """

    def __init__(
        self,
        min_area: Optional[float] = None,
        max_area: Optional[float] = None,
        min_score: float = 0.0,
    ) -> None:
        """Initialize the PostProcessor.

        Args:
            min_area: Minimum area threshold for detections.
            max_area: Maximum area threshold for detections.
            min_score: Minimum confidence score threshold.
        """
        self.min_area = min_area
        self.max_area = max_area
        self.min_score = min_score

    def process(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Apply post-processing to detections.

        Args:
            detections: List of detection dictionaries.

        Returns:
            Filtered list of detections.
        """
        filtered: List[Dict[str, Any]] = []

        for det in detections:
            # Filter by score
            if det["score"] < self.min_score:
                continue

            # Calculate area
            bbox = det["bbox"]
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])

            # Filter by area
            if self.min_area is not None and area < self.min_area:
                continue
            if self.max_area is not None and area > self.max_area:
                continue

            filtered.append(det)

        return filtered

    def filter_by_class(
        self, detections: List[Dict[str, Any]], classes: List[int]
    ) -> List[Dict[str, Any]]:
        """Filter detections by class IDs.

        Args:
            detections: List of detection dictionaries.
            classes: List of class IDs to keep.

        Returns:
            Filtered detections.
        """
        class_set = set(classes)
        return [d for d in detections if d["class"] in class_set]

    def apply_mask(
        self, detections: List[Dict[str, Any]], mask: np.ndarray
    ) -> List[Dict[str, Any]]:
        """Filter detections that overlap with a mask.

        Args:
            detections: List of detection dictionaries.
            mask: Binary mask (H, W) - detections in masked area are kept.

        Returns:
            Filtered detections.
        """
        if mask is None or len(detections) == 0:
            return detections

        h, w = mask.shape
        filtered: List[Dict[str, Any]] = []

        for det in detections:
            bbox = det["bbox"]
            # Check if bbox center is in mask
            cx = int((bbox[0] + bbox[2]) / 2)
            cy = int((bbox[1] + bbox[3]) / 2)

            if 0 <= cx < w and 0 <= cy < h and mask[cy, cx] > 0:
                filtered.append(det)

        return filtered


class NMSPostprocessor:
    """Non-Maximum Suppression post-processor for removing duplicate detections.

    Applies class-aware NMS to filter overlapping bounding boxes based on
    Intersection over Union (IoU) threshold.

    Attributes:
        iou_threshold: IoU threshold for suppression (0.0-1.0).
    """

    def __init__(self, iou_threshold: float = 0.5) -> None:
        """Initialize NMSPostprocessor.

        Args:
            iou_threshold: IoU threshold for NMS. Boxes with IoU >= threshold
                will be suppressed. Typical values: 0.5-0.7.
        """
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError(
                f"iou_threshold must be in [0.0, 1.0], got {iou_threshold}"
            )
        self.iou_threshold = iou_threshold

    def process(self, results: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Apply NMS to remove overlapping detections.

        Args:
            results: Dictionary containing:
                - 'boxes': Array of shape (N, 4) with [x1, y1, x2, y2] format.
                - 'scores': Array of shape (N,) with confidence scores.
                - 'classes': Array of shape (N,) with class IDs.

        Returns:
            Dictionary containing filtered results:
                - 'boxes': Array of shape (M, 4) with remaining boxes.
                - 'scores': Array of shape (M,) with remaining scores.
                - 'classes': Array of shape (M,) with remaining classes.
        """
        boxes = results.get("boxes", np.array([]))
        scores = results.get("scores", np.array([]))
        classes = results.get("classes", np.array([]))

        if len(boxes) == 0:
            return {
                "boxes": np.array([], dtype=np.float32).reshape(0, 4),
                "scores": np.array([], dtype=np.float32),
                "classes": np.array([], dtype=np.int32),
            }

        # Convert to numpy arrays if needed
        boxes = np.asarray(boxes, dtype=np.float32)
        scores = np.asarray(scores, dtype=np.float32)
        classes = np.asarray(classes, dtype=np.int32)

        # Apply class-aware NMS
        keep_boxes = []
        keep_scores = []
        keep_classes = []

        # Group by unique classes
        unique_classes = np.unique(classes)

        for cls in unique_classes:
            # Get indices for this class
            cls_mask = classes == cls
            cls_boxes = boxes[cls_mask]
            cls_scores = scores[cls_mask]

            # Apply NMS for this class
            cls_keep = self._nms_single_class(cls_boxes, cls_scores)

            # Collect results
            for idx in cls_keep:
                # Map back to original indices
                original_indices = np.where(cls_mask)[0]
                original_idx = original_indices[idx]
                keep_boxes.append(boxes[original_idx])
                keep_scores.append(scores[original_idx])
                keep_classes.append(classes[original_idx])

        if len(keep_boxes) == 0:
            return {
                "boxes": np.array([], dtype=np.float32).reshape(0, 4),
                "scores": np.array([], dtype=np.float32),
                "classes": np.array([], dtype=np.int32),
            }

        return {
            "boxes": np.array(keep_boxes, dtype=np.float32),
            "scores": np.array(keep_scores, dtype=np.float32),
            "classes": np.array(keep_classes, dtype=np.int32),
        }

    def _nms_single_class(self, boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """Apply NMS to a single class of detections.

        Args:
            boxes: Array of shape (N, 4) with [x1, y1, x2, y2] format.
            scores: Array of shape (N,) with confidence scores.

        Returns:
            Array of indices of boxes to keep.
        """
        if len(boxes) == 0:
            return np.array([], dtype=np.int32)

        # Sort by scores in descending order
        order = scores.argsort()[::-1]

        keep = []
        while len(order) > 0:
            # Select the box with highest score
            i = order[0]
            keep.append(i)

            if len(order) == 1:
                break

            # Compute IoU with remaining boxes
            remaining_indices = order[1:]
            ious = self._compute_iou(boxes[i], boxes[remaining_indices])

            # Keep boxes with IoU below threshold
            mask = ious < self.iou_threshold
            order = remaining_indices[mask]

        return np.array(keep, dtype=np.int32)

    def _compute_iou(self, box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Compute IoU between one box and multiple boxes.

        Args:
            box: Single box of shape (4,) with [x1, y1, x2, y2] format.
            boxes: Multiple boxes of shape (N, 4) with [x1, y1, x2, y2] format.

        Returns:
            Array of IoU values of shape (N,).
        """
        # Compute intersection coordinates
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])

        # Compute intersection area
        intersection = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

        # Compute union area
        box_area = (box[2] - box[0]) * (box[3] - box[1])
        boxes_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        union = box_area + boxes_area - intersection

        # Compute IoU
        iou = np.where(union > 0, intersection / union, 0.0)

        return iou

    def _get_overlap_region_mask(self, boxes: np.ndarray, patch_grid: Tuple[int, int]) -> np.ndarray:
        """Create mask indicating which boxes are in overlapping regions between patches.

        Args:
            boxes: Array of bounding boxes [x1, y1, x2, y2].
            patch_grid: (nx, ny) number of patches in x and y directions.

        Returns:
            Boolean mask where True indicates box is in an overlapping region.
        """
        nx, ny = patch_grid
        mask = np.zeros(len(boxes), dtype=bool)
        
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            
            # Check if center is in any overlap region
            # Calculate which patch this center belongs to
            patch_col = int(cx // self.stride)
            patch_row = int(cy // self.stride)
            
            # Check if near patch boundary (in overlap region)
            pos_in_patch_x = cx % self.stride
            pos_in_patch_y = cy % self.stride
            
            # If within overlap pixels from patch edge, it's in overlap region
            in_overlap_x = pos_in_patch_x < self.patch_overlap or pos_in_patch_x > (self.stride - self.patch_overlap)
            in_overlap_y = pos_in_patch_y < self.patch_overlap or pos_in_patch_y > (self.stride - self.patch_overlap)
            
            # Also check if near image edges (no overlap outside image)
            not_edge_x = patch_col > 0 and patch_col < nx - 1
            not_edge_y = patch_row > 0 and patch_row < ny - 1
            
            mask[i] = (in_overlap_x and not_edge_x) or (in_overlap_y and not_edge_y)
        
        return mask

    def _nms_overlap_aware(self, boxes: np.ndarray, scores: np.ndarray, overlap_mask: np.ndarray) -> np.ndarray:
        """Apply overlap-aware NMS: only suppress boxes in overlapping regions.

        Args:
            boxes: Array of bounding boxes.
            scores: Array of confidence scores.
            overlap_mask: Boolean mask indicating boxes in overlapping regions.

        Returns:
            Array of indices to keep.
        """
        if len(boxes) == 0:
            return np.array([], dtype=np.int32)
        
        # Keep all non-overlap boxes automatically
        keep = np.where(~overlap_mask)[0].tolist()
        
        # Only process overlap boxes with NMS
        overlap_indices = np.where(overlap_mask)[0]
        if len(overlap_indices) > 0:
            overlap_boxes = boxes[overlap_indices]
            overlap_scores = scores[overlap_indices]
            overlap_keep = self._nms_single_class(overlap_boxes, overlap_scores)
            # Map back to original indices
            keep.extend(overlap_indices[overlap_keep].tolist())
        
        # Sort by score to maintain consistent order
        keep = sorted(keep, key=lambda i: scores[i], reverse=True)
        return np.array(keep, dtype=np.int32)
