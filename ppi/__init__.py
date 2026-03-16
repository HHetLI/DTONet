"""PPI (Parallel Patch Inference) module for object detection."""

__version__ = "0.2.0"

from .slicer import ImageSlicer
from .inference import PatchInference
from .parallel_inference import ParallelPatchInference
from .two_stage_inference import TwoStageInference
from .async_processor import AsyncParallelProcessor
from .stitcher import ResultStitcher, CoordinateStitcher
from .postprocess import PostProcessor, NMSPostprocessor
from .pipeline import PPIPipeline
from .streaming_pipeline import StreamingPPIPipeline, async_streaming_pipeline

__all__ = [
    # Core components
    "ImageSlicer",
    "PatchInference",
    "ResultStitcher",
    "CoordinateStitcher",
    "PostProcessor",
    "NMSPostprocessor",
    # Advanced PPI components
    "ParallelPatchInference",
    "TwoStageInference",
    "AsyncParallelProcessor",
    "PPIPipeline",
    "ScannerInterface",
    "SimulatedScanner",
    "StreamingPPIPipeline",
    "async_streaming_pipeline"
]
