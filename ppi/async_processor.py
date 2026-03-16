"""Asynchronous parallel processor for hardware-synchronized scanning.

This module provides asynchronous processing capabilities that can
work in parallel with hardware scanning operations, effectively hiding
computation time within the inherent hardware delays.
"""

import asyncio
from typing import List, Dict, Any, Optional, Callable, Tuple, Coroutine
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import time

from .inference import PatchInference
from .slicer import ImageSlicer
from .stitcher import CoordinateStitcher


class AsyncParallelProcessor:
    """Asynchronous processor for hardware-synchronized scanning.

    This class implements the PPI strategy described in the DTONet paper
    where inference is performed in parallel with hardware scanning. Since
    mechanical movement is slower than GPU processing, computation time
    can be effectively hidden within the hardware delays.

    Attributes:
        model_path: Path to YOLO model weights.
        max_workers: Maximum number of concurrent inference operations.
        device: Device for inference.
        queue_size: Maximum size of the processing queue.
    """

    def __init__(
        self,
        model_path: str,
        max_workers: int = 4,
        device: str = "cpu",
        queue_size: int = 16,
    ) -> None:
        """Initialize the AsyncParallelProcessor.

        Args:
            model_path: Path to YOLO model weights.
            max_workers: Maximum concurrent inference operations.
            device: Device for inference ('cpu', 'cuda', etc.).
            queue_size: Maximum processing queue size.
        """
        self.model_path = model_path
        self.max_workers = max_workers
        self.device = device
        self.queue_size = queue_size

        # Thread pool for CPU-bound operations
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

        # Processing queue
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=queue_size)

        # Inference engine (initialized per worker)
        self._inference_cache: Dict[int, PatchInference] = {}

    async def process_patches(
        self,
        patches: List[np.ndarray],
        patch_bboxes: List[Tuple[int, int, int, int]],
        conf: float = 0.25,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> List[Dict[str, Any]]:
        """Process patches asynchronously with parallel execution.

        Args:
            patches: List of image patches.
            patch_bboxes: List of patch bounding boxes.
            conf: Confidence threshold.
            progress_callback: Optional progress callback(current, total).

        Returns:
            List of detection results for each patch.
        """
        if not patches:
            return []

        # Create async tasks for each patch
        tasks = []
        for i, (patch, bbox) in enumerate(zip(patches, patch_bboxes)):
            task = self._process_single_patch(patch, bbox, conf, i)
            tasks.append(task)

        # Process with limited concurrency
        semaphore = asyncio.Semaphore(self.max_workers)

        async def bounded_process(task: asyncio.Task, idx: int) -> Dict[str, Any]:
            async with semaphore:
                result = await task
                if progress_callback:
                    progress_callback(idx + 1, len(tasks))
                return result

        # Run all tasks with bounded concurrency
        bounded_tasks = [bounded_process(task, i) for i, task in enumerate(tasks)]

        results = await asyncio.gather(*bounded_tasks)

        return results

    async def _process_single_patch(
        self,
        patch: np.ndarray,
        bbox: Tuple[int, int, int, int],
        conf: float,
        patch_idx: int,
    ) -> Dict[str, Any]:
        """Process a single patch asynchronously.

        Args:
            patch: Image patch.
            bbox: Patch bounding box (x1, y1, x2, y2).
            conf: Confidence threshold.
            patch_idx: Patch index.

        Returns:
            Detection result dictionary.
        """
        # Run inference in thread pool (CPU-bound operation)
        loop = asyncio.get_event_loop()

        result = await loop.run_in_executor(
            self._executor,
            self._run_inference_sync,
            patch,
            conf,
            patch_idx,
        )

        # Transform coordinates
        if result["boxes"] is not None and len(result["boxes"]) > 0:
            offset_x, offset_y = bbox[0], bbox[1]
            result["boxes"][:, [0, 2]] += offset_x
            result["boxes"][:, [1, 3]] += offset_y

        result["patch_bbox"] = bbox
        result["patch_idx"] = patch_idx

        return result

    def _run_inference_sync(
        self,
        patch: np.ndarray,
        conf: float,
        worker_id: int,
    ) -> Dict[str, Any]:
        """Run inference synchronously (called from thread pool).

        Args:
            patch: Image patch.
            conf: Confidence threshold.
            worker_id: Worker ID for cache.

        Returns:
            Detection result dictionary.
        """
        # Get or create inference engine for this worker
        if worker_id not in self._inference_cache:
            self._inference_cache[worker_id] = PatchInference(
                model_path=self.model_path,
                device=self.device,
            )

        inference = self._inference_cache[worker_id]
        result = inference.predict_single(patch, conf=conf)

        # Extract detection data
        if result.boxes is None or len(result.boxes) == 0:
            return {
                "boxes": np.empty((0, 4), dtype=np.float32),
                "scores": np.empty(0, dtype=np.float32),
                "classes": np.empty(0, dtype=np.int32),
            }

        return {
            "boxes": result.boxes.xyxy.cpu().numpy(),
            "scores": result.boxes.conf.cpu().numpy(),
            "classes": result.boxes.cls.cpu().numpy().astype(np.int32),
        }

    def close(self) -> None:
        """Clean up resources."""
        self._executor.shutdown(wait=True)
        self._inference_cache.clear()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
        return False
