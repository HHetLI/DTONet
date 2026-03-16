"""PPI Pipeline - Complete Parallel Patch Inference pipeline.

This module provides a high-level pipeline that integrates all PPI components.
"""

from typing import List, Dict, Any, Optional, Tuple, Callable, Union
import numpy as np
import time

from .slicer import ImageSlicer
from .inference import PatchInference
from .parallel_inference import ParallelPatchInference
from .two_stage_inference import TwoStageInference
from .async_processor import AsyncParallelProcessor
from .stitcher import CoordinateStitcher, ResultStitcher
from .postprocess import NMSPostprocessor


class PPIPipeline:
    """Complete Parallel Patch Inference pipeline.

    This class provides a unified interface for running the complete
    PPI workflow as described in the DTONet paper.

    Attributes:
        model_path: Path to YOLO model weights.
        patch_size: Size of patches (width, height).
        overlap: Overlap between patches in pixels.
        num_workers: Number of parallel workers.
        use_two_stage: Whether to use two-stage detection.
        device: Device for inference.
    """

    def __init__(
        self,
        model_path: str,
        patch_size: Union[int, Tuple[int, int]] = 640,
        overlap: int = 128,
        num_workers: int = 4,
        use_two_stage: bool = True,
        use_async: bool = False,
        device: str = "cpu",
        conf_threshold: float = 0.25,
        nms_iou_threshold: float = 0.5,
        small_obj_threshold: int = 100,
    ) -> None:
        """Initialize the PPI Pipeline."""
        self.model_path = model_path
        self.patch_size = patch_size
        self.overlap = overlap
        self.num_workers = num_workers
        self.use_two_stage = use_two_stage
        self.use_async = use_async
        self.device = device
        self.conf_threshold = conf_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.small_obj_threshold = small_obj_threshold

        # Initialize components
        self._slicer: Optional[ImageSlicer] = None
        self._inference: Optional[Any] = None
        self._stitcher: Optional[CoordinateStitcher] = None
        self._nms: Optional[NMSPostprocessor] = None

    def _init_components(self, image_shape: Tuple[int, ...]) -> None:
        """Initialize pipeline components based on image shape."""
        # Image slicer
        self._slicer = ImageSlicer(
            patch_size=self.patch_size,
            overlap=self.overlap,
        )

        # Inference engine
        if self.use_two_stage:
            self._inference = TwoStageInference(
                model_path=self.model_path,
                device=self.device,
                small_obj_threshold=self.small_obj_threshold,
                conf_small=self.conf_threshold,
                conf_large=self.conf_threshold,
            )
        elif self.use_async:
            self._inference = AsyncParallelProcessor(
                model_path=self.model_path,
                max_workers=self.num_workers,
                device=self.device,
            )
        else:
            self._inference = ParallelPatchInference(
                model_path=self.model_path,
                num_workers=self.num_workers,
                device=self.device,
                use_processes=True,
            )

        # Stitcher
        patch_size_tuple = (
            (self.patch_size, self.patch_size)
            if isinstance(self.patch_size, int)
            else self.patch_size
        )
        self._stitcher = CoordinateStitcher(
            patch_size=patch_size_tuple[0],
            overlap=self.overlap,
        )

        # NMS post-processor
        self._nms = NMSPostprocessor(iou_threshold=self.nms_iou_threshold)

    def run(
        self,
        image: np.ndarray,
        progress_callback: Optional[Callable[[str, int, int], None]] = None,
    ) -> Dict[str, Any]:
        """Run the complete PPI pipeline on an image."""
        # Initialize components on first run
        if self._slicer is None:
            self._init_components(image.shape)

        timing = {}

        # Stage 1: Slice image into patches
        if progress_callback:
            progress_callback("slicing", 0, 1)

        start_time = time.time()
        patches, patch_bboxes, patch_ids = self._slicer.slice_image(image)
        timing["slicing"] = time.time() - start_time

        if progress_callback:
            progress_callback("slicing", 1, 1)

        # Stage 2: Run inference
        start_time = time.time()

        if self.use_two_stage:
            # Two-stage inference
            results = self._inference.predict(
                image=image,
                patches=patches,
                patch_bboxes=patch_bboxes,
                progress_callback=progress_callback,
            )
        elif self.use_async:
            # Async parallel inference
            import asyncio

            async def run_async():
                return await self._inference.process_patches(
                    patches=patches,
                    patch_bboxes=patch_bboxes,
                    conf=self.conf_threshold,
                    progress_callback=progress_callback,
                )

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                results = loop.run_until_complete(run_async())
            finally:
                loop.close()
        else:
            # Parallel inference with process pool
            grid_size = self._slicer.get_grid_size(image.shape)
            results = self._inference.predict(
                patches=patches,
                conf=self.conf_threshold,
                progress_callback=progress_callback,
                grid_size=grid_size,
                use_row_parallel=True,
            )

        timing["inference"] = time.time() - start_time

        # Stage 3: Stitch results (if needed)
        start_time = time.time()

        if isinstance(results, list):
            # Convert list of results to stitched format
            # This handles the parallel/async inference results
            pass  # Results already in list format

        timing["stitching"] = time.time() - start_time

        # Stage 4: Apply NMS
        start_time = time.time()

        if isinstance(results, dict) and "boxes" in results:
            # Results from two-stage inference
            final_results = self._nms.process(results)
        else:
            # Results from parallel inference (list of per-patch results)
            # Need to aggregate and apply NMS
            final_results = self._aggregate_and_nms(results, patch_bboxes)

        timing["nms"] = time.time() - start_time

        # Add timing information to results
        final_results["timing"] = timing
        final_results["num_patches"] = len(patches)

        return final_results

    def _aggregate_and_nms(
        self,
        results: List[Dict[str, Any]],
        patch_bboxes: List[Tuple[int, int, int, int]],
    ) -> Dict[str, np.ndarray]:
        """Aggregate per-patch results and apply NMS."""
        all_boxes = []
        all_scores = []
        all_classes = []

        for result, patch_bbox in zip(results, patch_bboxes):
            if result is None or "boxes" not in result:
                continue

            boxes = result["boxes"]
            if len(boxes) == 0:
                continue

            # Transform coordinates
            offset_x, offset_y = patch_bbox[0], patch_bbox[1]
            boxes_transformed = boxes.copy()
            boxes_transformed[:, [0, 2]] += offset_x
            boxes_transformed[:, [1, 3]] += offset_y

            all_boxes.append(boxes_transformed)
            all_scores.append(result["scores"])
            all_classes.append(result["classes"])

        if not all_boxes:
            return {
                "boxes": np.empty((0, 4), dtype=np.float32),
                "scores": np.empty(0, dtype=np.float32),
                "classes": np.empty(0, dtype=np.int32),
            }

        # Concatenate all results
        aggregated = {
            "boxes": np.concatenate(all_boxes, axis=0),
            "scores": np.concatenate(all_scores, axis=0),
            "classes": np.concatenate(all_classes, axis=0),
        }

        # Apply NMS
        return self._nms.process(aggregated)

    def close(self) -> None:
        """Clean up resources."""
        if hasattr(self, "_inference") and self._inference:
            if hasattr(self._inference, "close"):
                self._inference.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
        return False
