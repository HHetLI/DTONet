"""Visualization utilities for detection results.

This module provides functions to visualize detection results
on images with bounding boxes and labels.
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import cv2


class Visualizer:
    """Visualize detection results on images.

    Attributes:
        class_names: List of class names for labeling.
        colors: List of colors for each class.
        thickness: Line thickness for bounding boxes.
    """

    def __init__(
        self, class_names: Optional[List[str]] = None, thickness: int = 2
    ) -> None:
        """Initialize the Visualizer.

        Args:
            class_names: List of class name strings.
            thickness: Line thickness for bounding boxes.
        """
        self.class_names = class_names or []
        self.thickness = thickness
        self.colors = self._generate_colors(80)

    def _generate_colors(self, num_classes: int) -> List[Tuple[int, int, int]]:
        """Generate distinct colors for each class.

        Args:
            num_classes: Number of classes.

        Returns:
            List of BGR color tuples.
        """
        np.random.seed(42)
        colors = []
        for i in range(num_classes):
            hue = int(180 * i / num_classes)
            color = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
            colors.append(tuple(map(int, color)))
        return colors

    def draw_detections(
        self,
        image: np.ndarray,
        detections: List[Dict[str, Any]],
        show_score: bool = True,
    ) -> np.ndarray:
        """Draw detection bounding boxes on image.

        Args:
            image: Input image as numpy array.
            detections: List of detection dictionaries.
            show_score: Whether to show confidence scores.

        Returns:
            Image with drawn detections.
        """
        result = image.copy()

        for det in detections:
            bbox = det["bbox"]
            score = det["score"]
            cls = det["class"]

            # Get color for this class
            color = self.colors[cls % len(self.colors)]

            # Draw bounding box
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(result, (x1, y1), (x2, y2), color, self.thickness)

            # Draw label
            label = (
                self.class_names[cls] if cls < len(self.class_names) else f"class_{cls}"
            )
            if show_score:
                label = f"{label} {score:.2f}"

            # Draw background for text
            (text_w, text_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(result, (x1, y1 - text_h - 4), (x1 + text_w, y1), color, -1)

            # Draw text
            cv2.putText(
                result,
                label,
                (x1, y1 - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

        return result

    def create_grid_visualization(
        self,
        image: np.ndarray,
        bboxes: List[Tuple[int, int, int, int]],
        patch_size: Tuple[int, int],
    ) -> np.ndarray:
        """Visualize the patch grid on the image.

        Args:
            image: Input image.
            bboxes: List of patch bounding boxes.
            patch_size: Size of each patch (w, h).

        Returns:
            Image with grid overlay.
        """
        result = image.copy()

        for bbox in bboxes:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 1)

        return result
