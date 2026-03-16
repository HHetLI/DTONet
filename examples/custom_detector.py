"""Custom detector example.

This example demonstrates how to create a custom detector
by extending the base PatchInference class.
"""

from typing import List, Any, Optional
import numpy as np
from ultralytics import YOLO


class CustomDetector(PatchInference):
    """Custom detector with additional preprocessing and filtering.

    This class extends PatchInference to add custom preprocessing
    steps such as image augmentation and custom confidence handling.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        img_size: int = 640,
        augment: bool = False,
    ) -> None:
        """Initialize the CustomDetector.

        Args:
            model_path: Path to YOLO model weights.
            device: Device to run inference on.
            img_size: Input image size for model.
            augment: Whether to use test-time augmentation.
        """
        super().__init__(model_path, device)
        self.img_size = img_size
        self.augment = augment

    def preprocess(self, patch: np.ndarray) -> np.ndarray:
        """Apply preprocessing to a patch before inference.

        Args:
            patch: Input patch image.

        Returns:
            Preprocessed patch.
        """
        # Normalize to [0, 1]
        if patch.max() > 1.0:
            patch = patch.astype(np.float32) / 255.0
        return patch

    def predict_with_preprocessing(
        self, patches: List[np.ndarray], conf: float = 0.25
    ) -> List[Any]:
        """Run inference with preprocessing.

        Args:
            patches: List of image patches.
            conf: Confidence threshold.

        Returns:
            List of prediction results.
        """
        # Apply preprocessing
        processed = [self.preprocess(p) for p in patches]

        # Run inference
        results = self.model.predict(
            processed,
            conf=conf,
            imgsz=self.img_size,
            augment=self.augment,
            device=self.device,
        )

        return results

    def filter_low_confidence(
        self, results: List[Any], threshold: float = 0.3
    ) -> List[Any]:
        """Filter results by confidence threshold.

        Args:
            results: List of detection results.
            threshold: Confidence threshold.

        Returns:
            Filtered results.
        """
        filtered = []
        for result in results:
            if result.boxes is None:
                filtered.append(result)
                continue

            mask = result.boxes.conf > threshold
            result.boxes = result.boxes[mask]
            filtered.append(result)

        return filtered


def create_custom_detector(
    model_path: str,
    device: str = "cpu",
    img_size: int = 640,
    augment: bool = False,
    conf_threshold: float = 0.25,
) -> CustomDetector:
    """Factory function to create a custom detector.

    Args:
        model_path: Path to YOLO model weights.
        device: Device to run inference on.
        img_size: Input image size.
        augment: Whether to use TTA.
        conf_threshold: Confidence threshold.

    Returns:
        Configured CustomDetector instance.
    """
    detector = CustomDetector(
        model_path=model_path, device=device, img_size=img_size, augment=augment
    )
    detector.conf_threshold = conf_threshold
    return detector


if __name__ == "__main__":
    # Example usage
    print("Custom Detector Example")
    print("-" * 40)

    # This would require actual model and image paths to run
    print("Usage:")
    print("  from examples.custom_detector import create_custom_detector")
    print("  detector = create_custom_detector('yolov8n.pt')")
    print("  results = detector.predict_with_preprocessing(patches)")
