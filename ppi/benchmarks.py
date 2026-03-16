"""Performance benchmarks and tests for PPI module.

This module provides performance tests and benchmarks for comparing
different PPI implementations.
"""

import time
import numpy as np
from typing import Dict, Any, List, Callable
import statistics


def benchmark_inference(
    inference_func: Callable,
    patches: List[np.ndarray],
    num_runs: int = 5,
    warmup: int = 1,
) -> Dict[str, float]:
    """Benchmark an inference function.

    Args:
        inference_func: Function to benchmark (takes patches, returns results).
        patches: List of image patches to use for benchmarking.
        num_runs: Number of benchmark runs.
        warmup: Number of warmup runs (not counted).

    Returns:
        Dictionary with benchmark results:
            - mean_time: Mean execution time in seconds
            - std_time: Standard deviation of execution time
            - min_time: Minimum execution time
            - max_time: Maximum execution time
            - throughput: Patches per second
    """
    times = []

    # Warmup runs
    for _ in range(warmup):
        _ = inference_func(patches)

    # Benchmark runs
    for _ in range(num_runs):
        start_time = time.time()
        _ = inference_func(patches)
        end_time = time.time()
        times.append(end_time - start_time)

    # Calculate statistics
    mean_time = statistics.mean(times)
    std_time = statistics.stdev(times) if len(times) > 1 else 0.0
    min_time = min(times)
    max_time = max(times)
    throughput = len(patches) / mean_time if mean_time > 0 else 0.0

    return {
        "mean_time": mean_time,
        "std_time": std_time,
        "min_time": min_time,
        "max_time": max_time,
        "throughput": throughput,
        "num_patches": len(patches),
        "num_runs": num_runs,
    }


def compare_ppi_implementations(
    image: np.ndarray,
    model_path: str,
    patch_size: int = 640,
    overlap: int = 128,
    num_workers: int = 4,
    num_runs: int = 3,
) -> Dict[str, Dict[str, float]]:
    """Compare different PPI implementations.

    Args:
        image: Input image for testing.
        model_path: Path to YOLO model.
        patch_size: Size of patches.
        overlap: Overlap between patches.
        num_workers: Number of parallel workers.
        num_runs: Number of benchmark runs per implementation.

    Returns:
        Dictionary mapping implementation name to benchmark results.
    """
    from .slicer import ImageSlicer
    from .inference import PatchInference
    from .parallel_inference import ParallelPatchInference

    results = {}

    # Prepare patches
    slicer = ImageSlicer(patch_size=patch_size, overlap=overlap)
    patches, _ = slicer.slice_image(image)

    # 1. Sequential inference (baseline)
    print("Benchmarking sequential inference...")
    inference = PatchInference(model_path=model_path)

    def sequential_func(patches):
        return [inference.predict_single(p) for p in patches]

    results["sequential"] = benchmark_inference(
        sequential_func, patches, num_runs=num_runs
    )

    # 2. Parallel inference with process pool
    print("Benchmarking parallel inference...")
    parallel = ParallelPatchInference(
        model_path=model_path,
        num_workers=num_workers,
        device="cpu",
        use_processes=True,
    )

    def parallel_func(patches):
        return parallel.predict(patches)

    results["parallel"] = benchmark_inference(parallel_func, patches, num_runs=num_runs)

    # Print comparison
    print("\n" + "=" * 60)
    print("PPI Implementation Comparison")
    print("=" * 60)

    baseline_time = results["sequential"]["mean_time"]

    for name, bench in results.items():
        speedup = baseline_time / bench["mean_time"]
        print(f"\n{name.upper()}:")
        print(f"  Mean time: {bench['mean_time']:.3f}s ± {bench['std_time']:.3f}s")
        print(f"  Throughput: {bench['throughput']:.1f} patches/sec")
        print(f"  Speedup vs sequential: {speedup:.2f}x")

    print("=" * 60)

    return results


def test_ppi_correctness(
    image: np.ndarray,
    model_path: str,
    patch_size: int = 640,
    overlap: int = 128,
) -> Dict[str, Any]:
    """Test correctness of PPI implementations.

    Compares results from different implementations to ensure correctness.

    Args:
        image: Input image for testing.
        model_path: Path to YOLO model.
        patch_size: Size of patches.
        overlap: Overlap between patches.

    Returns:
        Dictionary with test results.
    """
    from .slicer import ImageSlicer
    from .inference import PatchInference
    from .pipeline import PPIPipeline

    print("Testing PPI correctness...")

    # Prepare patches
    slicer = ImageSlicer(patch_size=patch_size, overlap=overlap)
    patches, _ = slicer.slice_image(image)

    # Baseline: Sequential inference
    print("  Running sequential inference...")
    inference = PatchInference(model_path=model_path)
    baseline_results = [inference.predict_single(p) for p in patches]
    baseline_count = sum(
        1 for r in baseline_results if r.boxes is not None and len(r.boxes) > 0
    )

    # Test: PPI Pipeline
    print("  Running PPI pipeline...")
    pipeline = PPIPipeline(
        model_path=model_path,
        patch_size=patch_size,
        overlap=overlap,
        use_two_stage=False,
        use_async=False,
    )

    pipeline_results = pipeline.run(image)
    pipeline_count = len(pipeline_results.get("boxes", []))

    # Compare results
    print("\nCorrectness Test Results:")
    print("-" * 40)
    print(f"Sequential baseline detections: {baseline_count}")
    print(f"PPI pipeline detections: {pipeline_count}")
    print(
        f"Detection count match: {'PASS' if abs(baseline_count - pipeline_count) <= 2 else 'REVIEW'}"
    )
    print("-" * 40)

    return {
        "baseline_count": baseline_count,
        "pipeline_count": pipeline_count,
        "match": abs(baseline_count - pipeline_count) <= 2,
        "baseline_results": baseline_results,
        "pipeline_results": pipeline_results,
    }


if __name__ == "__main__":
    # Run tests if executed directly
    print("PPI Performance Benchmarks and Tests")
    print("=" * 60)
    print("\nTo run benchmarks, use:")
    print("  from ppi.benchmarks import compare_ppi_implementations")
    print("  results = compare_ppi_implementations(image, model_path)")
    print("\nTo test correctness, use:")
    print("  from ppi.benchmarks import test_ppi_correctness")
    print("  results = test_ppi_correctness(image, model_path)")
    print("=" * 60)
