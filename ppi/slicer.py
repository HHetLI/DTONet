"""Image slicer module for dividing large images into patches.

This module provides functionality to split large images into smaller overlapping
patches for parallel inference processing.
"""

import math
from typing import List, Tuple

import numpy as np
from PIL import Image


class ImageSlicer:
    """Split large images into overlapping patches for inference.

    Attributes:
        patch_size: Size of each patch (width, height).
        overlap: Overlap between adjacent patches in pixels.
    """

    def __init__(self, patch_size: int = 640, overlap: int = 128) -> None:
        """Initialize the ImageSlicer.

        Args:
            patch_size: Size of each patch (int or tuple of (width, height)).
                If int, both width and height use the same value.
            overlap: Number of pixels to overlap between adjacent patches.

        Raises:
            ValueError: If patch_size <= 0, overlap < 0, or overlap >= patch_size.
        """
        # Handle int or tuple input
        if isinstance(patch_size, int):
            self.patch_size = (patch_size, patch_size)
        else:
            self.patch_size = tuple(patch_size)

        self.overlap = overlap

        # Validate inputs
        pw, ph = self.patch_size
        if pw <= 0 or ph <= 0:
            raise ValueError(f"patch_size must be positive, got ({pw}, {ph})")
        if overlap < 0:
            raise ValueError(f"overlap must be non-negative, got {overlap}")
        if overlap >= min(pw, ph):
            raise ValueError(
                f"overlap ({overlap}) must be less than patch_size ({min(pw, ph)})"
            )

        # Calculate stride
        self._stride = (pw - overlap, ph - overlap)

    def slice_image(
        self, image: np.ndarray
    ) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]], List[Tuple[int, int, int]]]:
        """Split an image into overlapping patches.

        Args:
            image: Input image as numpy array (H, W, C).

        Returns:
            Tuple of (list of patches, list of bounding boxes, list of patch IDs).
            Each bounding box is (x_start, y_start, x_end, y_end).
            Each patch ID is (block_id, row_id, col_id) following Nvidia GPU thread modeling.

        Example:
            >>> import numpy as np
            >>> slicer = ImageSlicer(640, 128)
            >>> image = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
            >>> patches, bboxes, patch_ids = slicer.slice_image(image)
            >>> len(patches)
            6
        """
        Example:
            >>> import numpy as np
            >>> slicer = ImageSlicer(640, 128)
            >>> image = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
            >>> patches, bboxes, patch_ids = slicer.slice_image(image)
            >>> len(patches)
            6
        """
        h, w = image.shape[:2]
        pw, ph = self.patch_size
        stride_x, stride_y = self._stride

        patches: List[np.ndarray] = []
        bboxes: List[Tuple[int, int, int, int]] = []
        patch_ids: List[Tuple[int, int, int]] = []

        row_id = 0
        y = 0
        while y < h:
            col_id = 0
            x = 0
            while x < w:
                y_end = min(y + ph, h)
                x_end = min(x + pw, w)

                # Extract patch (will be padded if at edge)
                patch = image[y:y_end, x:x_end].copy()

                # Pad if necessary to maintain consistent patch size
                if patch.shape[0] < ph or patch.shape[1] < pw:
                    patch_padded = np.zeros((ph, pw, patch.shape[2]), dtype=patch.dtype)
                    patch_padded[: patch.shape[0], : patch.shape[1]] = patch
                    patch = patch_padded

                patches.append(patch)
                bboxes.append((x, y, x_end, y_end))
                patch_ids.append((0, row_id, col_id))  # block_id=0 for single image

                x += stride_x
                col_id += 1
            y += stride_y
            row_id += 1

        return patches, bboxes, patch_ids

    def get_grid_size(self, image_shape: Tuple[int, ...]) -> Tuple[int, int]:
        """Calculate the number of patches in x and y directions.

        Args:
            image_shape: Shape of the input image (H, W, C).

        Returns:
            Tuple of (num_patches_x, num_patches_y).

        Example:
            >>> slicer = ImageSlicer(640, 128)
            >>> slicer.get_grid_size((1080, 1920, 3))
            (3, 2)
        """
        h, w = image_shape[:2]
        pw, ph = self.patch_size
        stride_x, stride_y = self._stride

        # Grid calculation: num_patches = ceil((image_size - overlap) / (patch_size - overlap))
        nx = max(1, math.ceil((w - self.overlap) / stride_x) if stride_x > 0 else 1)
        ny = max(1, math.ceil((h - self.overlap) / stride_y) if stride_y > 0 else 1)

        return (nx, ny)

    def get_patch_positions(self, image_shape: Tuple[int, ...]) -> List[Tuple[int, int]]:
        """Get (col, row) positions for all patches in the grid.

        Args:
            image_shape: Shape of the input image (H, W, C).

        Returns:
            List of (col, row) tuples for each patch in raster scan order.
        """
        nx, ny = self.get_grid_size(image_shape)
        positions = []
        for row in range(ny):
            for col in range(nx):
                positions.append((col, row))
        return positions

    def _transform_coordinates(
        self, coords: np.ndarray, bboxes: List[Tuple[int, int, int, int]]
    ) -> np.ndarray:
        """Transform coordinates from patch space back to original image space.

        Args:
            coords: Array of coordinates in patch space, shape (N, 2) or (N, 4).
                For bbox: [x1, y1, x2, y2]
                For points: [x, y]
            bboxes: List of bounding boxes (x_start, y_start, x_end, y_end)
                for each patch.

        Returns:
            Array of transformed coordinates in original image space.

        Example:
            >>> slicer = ImageSlicer(640, 128)
            >>> coords = np.array([[100, 100, 200, 200]])
            >>> bboxes = [(0, 0, 640, 640)]
            >>> slicer._transform_coordinates(coords, bboxes)
            array([[100., 100., 200., 200.]])
        """
        if len(coords) == 0:
            return coords

        if len(coords) != len(bboxes):
            raise ValueError(
                f"Number of coords ({len(coords)}) must match bboxes ({len(bboxes)})"
            )

        transformed = []
        for i, bbox in enumerate(bboxes):
            x_offset, y_offset, _, _ = bbox
            # Add offset to all coordinates
            patch_coords = coords[i].copy()
            if len(patch_coords) == 4:
                # Bounding box: [x1, y1, x2, y2]
                transformed.append(
                    [
                        patch_coords[0] + x_offset,
                        patch_coords[1] + y_offset,
                        patch_coords[2] + x_offset,
                        patch_coords[3] + y_offset,
                    ]
                )
            else:
                # Point: [x, y]
                transformed.append(
                    [
                        patch_coords[0] + x_offset,
                        patch_coords[1] + y_offset,
                    ]
                )

        return np.array(transformed)

    def load_image(self, path: str) -> np.ndarray:
        """Load an image from file using PIL.

        Args:
            path: Path to the image file.

        Returns:
            Image as numpy array (H, W, C) in RGB format.

        Example:
            >>> slicer = ImageSlicer(640, 128)
            >>> image = slicer.load_image("example.jpg")
            >>> image.shape
            (1080, 1920, 3)
        """
        img = Image.open(path)
        if img.mode != "RGB":
            img = img.convert("RGB")
        return np.array(img)
