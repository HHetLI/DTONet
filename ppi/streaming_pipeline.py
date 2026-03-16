"""Streaming PPI pipeline for scan-while-infer processing.

This module implements the streaming parallel patch inference pipeline
described in the DTONet paper, enabling real-time processing of images
as they are being scanned by hardware.
"""

import asyncio
import queue
from typing import List, Dict, Any, Optional, Tuple, Callable
import numpy as np
from concurrent.futures import ThreadPoolExecutor

from .inference import PatchInference
from .stitcher import ResultStitcher
from .postprocess import NMSPostprocessor
from .hardware import ScannerInterface


class StreamingPPIPipeline:
    """Streaming Parallel Patch Inference pipeline for scan-while-infer processing.

    This pipeline implements the real-time processing flow described in the
    DTONet paper, where patches are processed as they are scanned by the
    hardware, effectively hiding computation latency within the scanning time.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        conf_threshold: float = 0.25,
        nms_iou_threshold: float = 0.5,
        overlap_weight: float = 0.7,
        num_workers: int = 4,
    ) -> None:
        """Initialize the streaming PPI pipeline.

        Args:
            model_path: Path to the YOLO model weights.
            device: Device to run inference on ('cpu', 'cuda', etc.).
            conf_threshold: Confidence threshold for detections.
            nms_iou_threshold: IoU threshold for NMS post-processing.
            overlap_weight: Weight for detections in overlapping regions.
            num_workers: Number of worker threads for parallel inference.
        """
        self.model_path = model_path
        self.device = device
        self.conf_threshold = conf_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.overlap_weight = overlap_weight
        self.num_workers = num_workers

        # Initialize components
        self._inference: Optional[PatchInference] = None
        self._stitcher = ResultStitcher(
            overlap_threshold=nms_iou_threshold, overlap_weight=overlap_weight
        )
        self._nms = NMSPostprocessor(iou_threshold=nms_iou_threshold)

        # State management
        self._patch_buffer: Dict[Tuple[int, int, int], Tuple[np.ndarray, Any]] = {}
        self._patch_bboxes: Dict[Tuple[int, int, int], Tuple[int, int, int, int]] = {}
        self._processing_queue: queue.Queue = queue.Queue()
        self._result_queue: queue.Queue = queue.Queue()
        self._is_running = False
        self._scanner: Optional[ScannerInterface] = None
        self._executor: Optional[ThreadPoolExecutor] = None

        # Callbacks
        self._patch_processed_callback: Optional[
            Callable[[int, int, int, Any], None]
        ] = None
        self._scan_complete_callback: Optional[Callable[[Dict[str, Any]], None]] = None

        # Image dimensions
        self._image_width: int = 0
        self._image_height: int = 0
        self._patch_size: Tuple[int, int] = (0, 0)
        self._overlap: int = 0
        self._stride: int = 0

    def register_callbacks(
        self,
        patch_processed: Optional[Callable[[int, int, int, Any], None]] = None,
        scan_complete: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        """Register callback functions for pipeline events.

        Args:
            patch_processed: Callback when a patch is processed.
                Receives (block_id, row_id, col_id, result)
            scan_complete: Callback when scanning and processing is complete.
                Receives the final detection results.
        """
        self._patch_processed_callback = patch_processed
        self._scan_complete_callback = scan_complete

    def start(
        self,
        scanner: ScannerInterface,
        image_dimensions: Tuple[int, int],
    ) -> None:
        """Start the streaming pipeline with a scanner.

        Args:
            scanner: Scanner interface implementation.
            image_dimensions: (width, height) of the full image being scanned.
        """
        if self._is_running:
            raise RuntimeError("Pipeline is already running")

        self._scanner = scanner
        self._image_width, self._image_height = image_dimensions
        self._patch_size = scanner.patch_size
        self._overlap = scanner.overlap
        self._stride = self._patch_size[0] - self._overlap

        # Initialize inference engine
        self._inference = PatchInference(
            model_path=self.model_path,
            device=self.device,
        )

        # Reset state
        self._patch_buffer.clear()
        self._patch_bboxes.clear()

        # Start worker threads
        self._is_running = True
        self._executor = ThreadPoolExecutor(max_workers=self.num_workers)

        # Register scanner callback
        scanner.register_patch_callback(self._on_patch_scanned)

        # Start processing threads
        for _ in range(self.num_workers):
            self._executor.submit(self._processing_worker)

        # Start completion monitor thread
        import threading

        self._monitor_thread = threading.Thread(target=self._completion_monitor)
        self._monitor_thread.daemon = True
        self._monitor_thread.start()

        # Start scanning
        scan_area = (0, 0, image_dimensions[0], image_dimensions[1])
        scanner.start_scan(scan_area)

    def stop(self) -> None:
        """Stop the pipeline and all processing."""
        self._is_running = False

        if self._scanner and self._scanner.is_scanning():
            self._scanner.stop_scan()

        if self._executor:
            self._executor.shutdown(wait=True)

        if hasattr(self, "_monitor_thread"):
            self._monitor_thread.join(timeout=1.0)

    def get_results(self, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Get the final results when processing is complete.

        Args:
            timeout: Maximum time to wait for results in seconds.

        Returns:
            Final detection results if available, None otherwise.
        """
        try:
            return self._result_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _on_patch_scanned(
        self, patch: np.ndarray, block_id: int, row_id: int, col_id: int
    ) -> None:
        """Callback when a new patch is scanned by the hardware."""
        if not self._is_running:
            return

        # Calculate patch bounding box in global coordinates
        x = col_id * self._stride
        y = row_id * self._stride
        x_end = min(x + self._patch_size[0], self._image_width)
        y_end = min(y + self._patch_size[1], self._image_height)
        bbox = (x, y, x_end, y_end)

        # Store patch info
        patch_key = (block_id, row_id, col_id)
        self._patch_bboxes[patch_key] = bbox

        # Submit to processing queue
        self._processing_queue.put((patch_key, patch, bbox))

    def _processing_worker(self) -> None:
        """Worker thread for processing patches."""
        while self._is_running or not self._processing_queue.empty():
            try:
                patch_key, patch, bbox = self._processing_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                # Run inference on patch
                result = self._inference.predict_single(patch, conf=self.conf_threshold)

                # Store result
                self._patch_buffer[patch_key] = (patch, result)

                # Invoke callback if registered
                if self._patch_processed_callback:
                    block_id, row_id, col_id = patch_key
                    self._patch_processed_callback(block_id, row_id, col_id, result)

            except Exception as e:
                print(f"Error processing patch {patch_key}: {e}")
            finally:
                self._processing_queue.task_done()

    def _completion_monitor(self) -> None:
        """Monitor scan completion and assemble final results."""
        import time

        # Wait for scan to complete
        while self._scanner and self._scanner.is_scanning():
            time.sleep(0.1)

        # Wait for all processing to complete
        self._processing_queue.join()

        if not self._is_running:
            return

        # Assemble all results
        all_detections = []
        all_bboxes = []

        for patch_key, (patch, result) in self._patch_buffer.items():
            bbox = self._patch_bboxes[patch_key]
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
                all_bboxes.append(bbox)

        # Apply overlap-aware stitching and NMS
        stitched = self._stitcher._weight_overlap_detections(all_detections, all_bboxes)

        # Convert to NMS input format
        if stitched:
            boxes = np.array([d["bbox"] for d in stitched])
            scores = np.array([d["score"] for d in stitched])
            classes = np.array([d["class"] for d in stitched])

            nms_results = self._nms.process(
                {
                    "boxes": boxes,
                    "scores": scores,
                    "classes": classes,
                }
            )
        else:
            nms_results = {
                "boxes": np.empty((0, 4), dtype=np.float32),
                "scores": np.empty(0, dtype=np.float32),
                "classes": np.empty(0, dtype=np.int32),
            }

        # Add metadata
        final_results = {
            **nms_results,
            "num_patches_processed": len(self._patch_buffer),
            "image_dimensions": (self._image_width, self._image_height),
        }

        # Put results in queue
        self._result_queue.put(final_results)

        # Invoke completion callback
        if self._scan_complete_callback:
            self._scan_complete_callback(final_results)

        self._is_running = False


async def async_streaming_pipeline(
    scanner: ScannerInterface,
    model_path: str,
    image_dimensions: Tuple[int, int],
    device: str = "cpu",
    conf_threshold: float = 0.25,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> Dict[str, Any]:
    """Async version of the streaming PPI pipeline.

    Args:
        scanner: Scanner interface implementation.
        model_path: Path to YOLO model weights.
        image_dimensions: (width, height) of the full image.
        device: Inference device.
        conf_threshold: Detection confidence threshold.
        progress_callback: Optional callback for progress updates (0.0 to 1.0).

    Returns:
        Final detection results.
    """
    pipeline = StreamingPPIPipeline(
        model_path=model_path,
        device=device,
        conf_threshold=conf_threshold,
    )

    results_future = asyncio.Future()

    def on_complete(results: Dict[str, Any]) -> None:
        if not results_future.done():
            results_future.set_result(results)

    pipeline.register_callbacks(scan_complete=on_complete)

    # Start pipeline
    pipeline.start(scanner, image_dimensions)

    # Monitor progress
    while scanner.is_scanning() or pipeline._is_running:
        if progress_callback:
            progress = scanner.get_scan_progress()
            progress_callback(progress)
        await asyncio.sleep(0.1)

    # Wait for results
    results = await results_future

    pipeline.stop()
    return results
