"""I/O utilities for reading and writing images and annotations.

This module provides functions for loading images, saving results,
and handling various image formats.
"""

from typing import Optional, Tuple, List, Dict, Any
import os
import numpy as np
import cv2


class ImageIO:
    """Handle image reading and writing operations.

    Attributes:
        supported_formats: List of supported image file extensions.
    """

    supported_formats = [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"]

    @staticmethod
    def read_image(path: str, grayscale: bool = False) -> np.ndarray:
        """Read an image from file.

        Args:
            path: Path to the image file.
            grayscale: Whether to read as grayscale.

        Returns:
            Image as numpy array.

        Raises:
            FileNotFoundError: If the image file doesn't exist.
            ValueError: If the image format is not supported.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Image not found: {path}")

        ext = os.path.splitext(path)[1].lower()
        if ext not in ImageIO.supported_formats:
            raise ValueError(f"Unsupported image format: {ext}")

        flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
        image = cv2.imread(path, flag)

        if image is None:
            raise ValueError(f"Failed to read image: {path}")

        return image

    @staticmethod
    def write_image(path: str, image: np.ndarray) -> None:
        """Write an image to file.

        Args:
            path: Output path for the image.
            image: Image as numpy array.

        Raises:
            ValueError: If the image format is not supported.
        """
        ext = os.path.splitext(path)[1].lower()
        if ext not in ImageIO.supported_formats:
            raise ValueError(f"Unsupported image format: {ext}")

        # Create directory if needed
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        cv2.imwrite(path, image)

    @staticmethod
    def load_image_batch(
        paths: List[str], resize: Optional[Tuple[int, int]] = None
    ) -> List[np.ndarray]:
        """Load a batch of images.

        Args:
            paths: List of image file paths.
            resize: Optional (width, height) to resize images.

        Returns:
            List of images as numpy arrays.
        """
        images = []
        for path in paths:
            img = ImageIO.read_image(path)
            if resize is not None:
                img = cv2.resize(img, resize)
            images.append(img)
        return images

    @staticmethod
    def save_detections(
        path: str,
        detections: List[Dict[str, Any]],
        image_shape: Optional[Tuple[int, int]] = None,
    ) -> None:
        """Save detections to a JSON file.

        Args:
            path: Output path for the detections file.
            detections: List of detection dictionaries.
            image_shape: Optional (height, width) of the original image.
        """
        import json

        data = {
            "detections": detections,
            "image_shape": image_shape,
        }

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @staticmethod
    def load_detections(path: str) -> Dict[str, Any]:
        """Load detections from a JSON file.

        Args:
            path: Path to the detections file.

        Returns:
            Dictionary with detections and metadata.
        """
        import json

        with open(path, "r") as f:
            data = json.load(f)

        return data
