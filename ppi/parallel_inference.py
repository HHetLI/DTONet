"""Parallel patch inference module with multi-processing support.

This module provides parallel inference capabilities for processing
image patches concurrently using multiple processes or threads.
"""

from typing import List, Dict, Any, Optional, Callable, Tuple
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing as mp
from functools import partial
import numpy as np
from ultralytics import YOLO


class ParallelPatchInference:
    """Run parallel inference on image patches using multiple workers.

    This class implements the PPI (Parallel Patch Inference) strategy
    described in the DTONet paper, enabling concurrent processing of
    image patches to accelerate inference on high-resolution images.

    Attributes:
        model_path: Path to the YOLO model weights.
        num_workers: Number of parallel workers (processes or threads).
        device: Device to run inference on ('cpu', 'cuda', 'mps').
        use_processes: Whether to use processes (True) or threads (False).
    """

    def __init__(
        self,
        model_path: str,
        num_workers: Optional[int] = None,
        device: str = "cpu",
        use_processes: bool = True,
    ) -> None:
        """Initialize the ParallelPatchInference.

        Args:
            model_path: Path to the YOLO model weights file.
            num_workers: Number of parallel workers. If None, uses CPU count.
            device: Device to run inference on.
            use_processes: If True, uses ProcessPoolExecutor; otherwise ThreadPoolExecutor.
        """
        self.model_path = model_path
        self.device = device
        self.use_processes = use_processes

        # Determine number of workers
        if num_workers is None:
            self.num_workers = mp.cpu_count()
        else:
            self.num_workers = num_workers

        # For GPU inference, limit workers to avoid OOM
        if device.startswith("cuda"):
            self.num_workers = min(self.num_workers, 4)

    def predict(
        self,
        patches: List[np.ndarray],
        conf: float = 0.25,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        grid_size: Optional[Tuple[int, int]] = None,
        use_row_parallel: bool = True,
    ) -> List[Any]:
        """Run parallel inference on a list of image patches.

        Args:
            patches: List of image patches as numpy arrays.
            conf: Confidence threshold for detections.
            progress_callback: Optional callback function(progress, total).
            grid_size: Optional (nx, ny) grid size for row-parallel scheduling.
            use_row_parallel: Whether to use row-level parallel scheduling (default: True).

        Returns:
            List of prediction results in the same order as input patches.
        """
        if not patches:
            return []

        # For small batches, use sequential processing to avoid overhead
        if len(patches) <= 2:
            return self._predict_sequential(patches, conf)

        # Use parallel processing for larger batches
        return self._predict_parallel(patches, conf, progress_callback, grid_size, use_row_parallel)

    def _predict_sequential(self, patches: List[np.ndarray], conf: float) -> List[Any]:
        """Run sequential inference (for small batches)."""
        model = YOLO(self.model_path)
        results = []
        for patch in patches:
            result = model.predict(patch, conf=conf, device=self.device, verbose=False)
            results.append(result[0])
        return results

    def _predict_parallel(
        self,
        patches: List[np.ndarray],
        conf: float,
        progress_callback: Optional[Callable[[int, int], None]],
        grid_size: Optional[Tuple[int, int]] = None,
        use_row_parallel: bool = True,
    ) -> List[Any]:
        """Run parallel inference using process/thread pool."""
        # Create batches for each worker
        if use_row_parallel and grid_size is not None:
            # Row-level parallel scheduling: assign entire rows to workers
            nx, ny = grid_size
            batches = []
            current_idx = 0
            for row in range(ny):
                # Get all patches in this row
                row_patches = patches[current_idx : current_idx + nx]
                batches.append(row_patches)
                current_idx += nx
        else:
            # Original batch scheduling: split into equal sized batches
            batch_size = max(1, len(patches) // self.num_workers)
            batches = [
                patches[i : i + batch_size] for i in range(0, len(patches), batch_size)
            ]

        # Prepare worker function
        worker_func = partial(
            _inference_worker,
            model_path=self.model_path,
            conf=conf,
            device=self.device,
        )

        # Execute in parallel
        results_map = {}  # Map to preserve order

        Executor = ProcessPoolExecutor if self.use_processes else ThreadPoolExecutor

        with Executor(max_workers=self.num_workers) as executor:
            # Submit all batches
            future_to_idx = {
                executor.submit(worker_func, batch): idx
                for idx, batch in enumerate(batches)
            }

            # Collect results as they complete
            completed = 0
            for future in as_completed(future_to_idx):
                batch_idx = future_to_idx[future]
                try:
                    batch_results = future.result()
                    results_map[batch_idx] = batch_results
                except Exception as e:
                    print(f"Error processing batch {batch_idx}: {e}")
                    results_map[batch_idx] = []

                completed += 1
                if progress_callback:
                    progress_callback(completed, len(batches))

        # Flatten results in original order
        all_results = []
        for i in range(len(batches)):
            all_results.extend(results_map.get(i, []))

        return all_results


def _inference_worker(
    patches: List[np.ndarray],
    model_path: str,
    conf: float,
    device: str,
) -> List[Any]:
    """Worker function for parallel inference.

    This function runs in a separate process/thread and processes
    a batch of patches.

    Args:
        patches: List of image patches to process.
        model_path: Path to YOLO model.
        conf: Confidence threshold.
        device: Device to use.

    Returns:
        List of detection results.
    """
    model = YOLO(model_path)
    results = []

    for patch in patches:
        try:
            result = model.predict(
                patch,
                conf=conf,
                device=device,
                verbose=False,
            )
            results.append(result[0])
        except Exception as e:
            print(f"Error processing patch: {e}")
            # Return empty result
            results.append(None)

    return results
