# New Histogram Equalization

Implementation of the paper [A New Histogram Equalization Method for Digital Image Enhancement and Brightness Preservation (2021)](https://arxiv.org/pdf/2101.05922v1.pdf), which introduces a new algorithm for grayscale histogram equalization to improve image contrast.

## Usage

```python
import numpy as np
from Improved_Equalization import equalize_image

# bw_image must be a 2-D uint8 numpy array
result = equalize_image(bw_image)

# Optionally restrict histogram computation to a sub-region
# (mapping is still applied to the full image)
mask = bw_image > 50
result = equalize_image(bw_image, considered_region=mask)
```

## Requirements

Core algorithm — NumPy only:

```
pip install numpy
```

The `Illustrated_Algorithm.ipynb` notebook also requires OpenCV:

```
pip install numpy opencv-python
```

## Notes

In some cases the output is visually better than OpenCV's standard histogram equalization. The result for the cameraman image (included in `examples/`) does not match the paper's figure as closely as expected — this may be a implementation detail.

## Examples

Example images are in the `examples/` directory.

## Performance

Benchmarked on random grayscale images (NumPy 2.x, single core):

| Image size | Time |
|---|---|
| 256 × 256 | ~1 ms |
| 1024 × 768 | ~4 ms |
| 2048 × 2048 | ~40 ms |
