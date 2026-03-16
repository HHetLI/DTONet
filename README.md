# PPI (Parallel Patch Inference) Module

Parallel Patch Inference module based on the DTONet paper, designed for object detection in high-resolution images.

## Features

- ✅ **Image Slicing**: Split high-resolution images into overlapping patches
- ✅ **Parallel Inference**: Multi-process parallel processing of patches
- ✅ **Coordinate Stitching**: Precise coordinate transformation with overlap handling
- ✅ **NMS Post-processing**: Standard NMS algorithm with class-aware NMS support
- ✅ **YOLO Integration**: Built on Ultralytics YOLO models
- ✅ **Visualization**: Draw detection boxes and labels on images
- ✅ **Row-level Parallel Scheduling**: Task allocation by image rows for cache efficiency
- ✅ **Overlap Region Optimization**: Confidence weighting for detections in overlapping regions
- ✅ **Overlap-aware NMS**: Execute NMS only in overlapping regions for improved efficiency
- ✅ **Streaming Inference**: Scan-while-infer to hide computation latency

## Installation

```bash
# Clone or download the project
cd dtonet

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Basic Usage

```python
from ppi import ImageSlicer, PatchInference, CoordinateStitcher, NMSPostprocessor
from utils import ImageIO, Visualizer

# 1. Load image
image = ImageIO.read_image("input.jpg")

# 2. Slice
slicer = ImageSlicer(patch_size=640, overlap=64)
patches, bboxes, patch_ids = slicer.slice_image(image)

# 3. Inference
inference = PatchInference(model_path="yolov8n.pt")
results = inference.predict(patches)

# 4. Stitch
stitcher = CoordinateStitcher()
detections = stitcher.stitch(results, bboxes)

# 5. Post-process
postprocessor = NMSPostprocessor(iou_threshold=0.5)
detections = postprocessor.process(detections)

# 6. Visualize
visualizer = Visualizer()
output = visualizer.draw_detections(image, detections)
ImageIO.write_image("output.jpg", output)
```

## Dependencies

- ultralytics >= 8.0.0
- opencv-python >= 4.5.0
- numpy >= 1.20.0
- Pillow >= 8.0.0
- torch >= 2.0.0

## License

MIT License

## Citation

If you use this code in your research, please cite:

```bibtex
@article{Li2026DTONet,
  author = {Yuchen Li and Xuan Du and Jiexian Ye and Chufeng Jin and Yang Chen and Zaozao Chen and Zhongze Gu},
  title = {Development of deep learning "DTONet" for accurate detection of tumor organoids},
  journal = {Biomedical Signal Processing and Control},
  volume = {120},
  number = {Part A},
  pages = {109824},
  year = {2026},
  issn = {1746-8094},
  doi = {10.1016/j.bspc.2026.109824},
  publisher = {Elsevier}
}
```
