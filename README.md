# Project 24: Semantic Segmentation with DeepLabV3+

This project implements a semantic segmentation pipeline using a pre-trained DeepLabV3 model from TensorFlow Hub. It downloads a test image (e.g., of dogs), runs inference using a MobileNetV2-backed DeepLabV3 model, maps predicted pixel-level labels to custom class colors, overlays them on the original image, and saves the comparison.

## Results Visualizer

![Results](deeplabv3_results.png)

## How It Works

### DeepLabV3 Architecture
DeepLabV3 is a state-of-the-art model for semantic image segmentation. It handles the problem of segmenting objects at multiple scales by introducing:
1. **Atrous Convolution (Dilated Convolution):** Allows the model to explicitly control the resolution at which feature responses are computed within Deep Neural Networks, effectively expanding the receptive field without increasing the number of parameters.
2. **Atrous Spatial Pyramid Pooling (ASPP):** Probes convolutional features at multiple sampling rates and effective fields-of-view, capturing robust multi-scale contextual information.

In this project, we use the official MobileNetV2-backed DeepLabV3 model from TensorFlow Hub, optimized into the TensorFlow Lite format.

### PASCAL VOC Classes
The model is trained on the PASCAL VOC dataset, supporting 21 classes:
0. `background`
1. `aeroplane`
2. `bicycle`
3. `bird`
4. `boat`
5. `bottle`
6. `bus`
7. `car`
8. `cat`
9. `chair`
10. `cow`
11. `diningtable`
12. `dog`
13. `horse`
14. `motorbike`
15. `person`
16. `pottedplant`
17. `sheep`
18. `sofa`
19. `train`
20. `tvmonitor`

## Setup & Execution

### Prerequisites
Make sure TensorFlow, NumPy, Pillow, and OpenCV are installed:
```bash
pip install tensorflow numpy opencv-python pillow
```

### Running the Script
Run the segmentation script:
```bash
python main.py
```

Upon execution, the script will:
1. Download the pre-trained DeepLabV3 model in TFLite format from TF Hub.
2. Download a test image (with synthetic fallback).
3. Preprocess the image to `(257, 257)` float32 tensors normalized to `[-1, 1]`.
4. Perform inference and run ArgMax across the output channels.
5. Apply a high-quality semi-transparent color overlay mapping.
6. Save the side-by-side visualization as `deeplabv3_results.png`.
