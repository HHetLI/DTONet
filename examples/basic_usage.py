"""Basic usage example for the PPI module.

This example demonstrates how to use the PPI module for
parallel patch inference on large images.
"""

from typing import Tuple
import numpy as np

# Import PPI modules
from ppi import ImageSlicer, PatchInference, ResultStitcher, PostProcessor
from utils import Visualizer, ImageIO


def run_inference(
    image_path: str,
    model_path: str,
    output_path: str,
    patch_size: Tuple[int, int] = (640, 640),
    overlap: int = 128,
) -> None:
    """Run complete PPI inference pipeline.

    Args:
        image_path: Path to input image.
        model_path: Path to YOLO model weights.
        output_path: Path to save output image.
        patch_size: Size of patches (width, height).
        overlap: Overlap between patches.
    """
    # Load image
    print(f"Loading image: {image_path}")
    image = ImageIO.read_image(image_path)
    print(f"Image shape: {image.shape}")

    # Initialize components
    slicer = ImageSlicer(patch_size=patch_size, overlap=overlap)
    inference = PatchInference(model_path=model_path)
    stitcher = ResultStitcher()
    postprocessor = PostProcessor(min_score=0.25)

    # Slice image into patches
    print("Slicing image into patches...")
    patches, bboxes = slicer.slice_image(image)
    print(f"Created {len(patches)} patches")

    # Run inference on patches
    print("Running inference on patches...")
    results = inference.predict(patches)

    # Stitch results
    print("Stitching results...")
    detections = stitcher.stitch(results, bboxes)
    print(f"Total detections before post-processing: {len(detections)}")

    # Post-process
    detections = postprocessor.process(detections)
    print(f"Detections after post-processing: {len(detections)}")

    # Visualize results
    print("Visualizing results...")
    visualizer = Visualizer()
    output_image = visualizer.draw_detections(image, detections)

    # Save output
    print(f"Saving output to: {output_path}")
    ImageIO.write_image(output_path, output_image)

    print("Done!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="PPI Basic Usage Example")
    parser.add_argument("--image", type=str, required=True, help="Input image path")
    parser.add_argument("--model", type=str, required=True, help="YOLO model path")
    parser.add_argument(
        "--output", type=str, default="output.jpg", help="Output image path"
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        nargs=2,
        default=[640, 640],
        help="Patch size (width height)",
    )
    parser.add_argument("--overlap", type=int, default=128, help="Patch overlap")

    args = parser.parse_args()

    run_inference(
        image_path=args.image,
        model_path=args.model,
        output_path=args.output,
        patch_size=tuple(args.patch_size),
        overlap=args.overlap,
    )
