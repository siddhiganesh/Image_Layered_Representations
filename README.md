
![alt text](demo.gif)

# Layered Representations from a Single Image

An end-to-end computer vision application that decomposes a single RGB image into multiple meaningful, transparent RGBA layers. The layers represent individual objects and semantic scene regions and are ordered from near to far using monocular depth estimation.

## 🎯 Project Objective

The objective is to transform a single RGB image into a layered representation by performing:

- Instance segmentation and object detection.
- Monocular depth estimation.
- Semantic scene segmentation.
- Semantic grouping and duplicate suppression.
- Mask boundary refinement.
- Depth-based layer ordering.
- RGBA layer generation.
- Image compositing and reconstruction.

## 🛠️ Hardware & Setup

The project uses pretrained deep learning models and benefits from an NVIDIA GPU with CUDA support.

**Development hardware:**
- GPU: NVIDIA GeForce GTX 1650 (4 GB VRAM).
- RAM: 16 GB.
- Python: 3.12.

### Prerequisites

1. **Python:** Python 3.10 or later.
2. **NVIDIA Driver:** An up-to-date NVIDIA driver for CUDA support.
3. **PyTorch:** A CUDA-compatible PyTorch installation is recommended.
4. **Git:** Required if cloning the repository.

### Installation Steps (Windows)

**1. Clone or download the repository.**

**2. Create and activate a virtual environment:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**3. Install dependencies:**

```bash
pip install -r requirements.txt
```

**4. Install PyTorch with CUDA support:**

Install a PyTorch version compatible with your NVIDIA driver and system configuration. Refer to the official PyTorch installation instructions:

https://pytorch.org/get-started/locally/

Verify CUDA availability:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

**5. Download Model Weights:**

The project requires the following pretrained models:

| Model | Purpose | Weight / Checkpoint |
|---|---|---|
| YOLO26x-seg | Object detection and instance segmentation | `yolo26x-seg.pt` |
| YOLO26x-depth | Monocular depth estimation | `yolo26x-depth.pt` |
| Mask2Former Swin-Large | Semantic scene segmentation | `facebook/mask2former-swin-large-ade-semantic` |

Place the YOLO model weights inside the `models_weights/` directory:

```text
models_weights/
├── yolo26x-seg.pt
└── yolo26x-depth.pt
```

Mask2Former uses its pretrained Hugging Face checkpoint:

https://huggingface.co/facebook/mask2former-swin-large-ade-semantic

**Note:** Ensure that the model weight filenames and paths match those specified in `config.py`. Mask2Former may require an internet connection the first time its checkpoint is downloaded.

**6. Run the application:**

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

## ⚙️ How the Pipeline Works

The application processes an input image through the following stages:

### 1. Image Preprocessing

The input RGB image is loaded, converted to RGB and resized to the configured processing resolution (default: 640 pixels on the longest side).

### 2. Monocular Depth Estimation

YOLO26x-depth generates a dense depth map representing the estimated distance of pixels in the input image.

The depth values are used to estimate the relative ordering of foreground objects and scene regions.

### 3. Instance Segmentation

YOLO26x-seg detects individual foreground objects and generates pixel-level instance masks.

Each detected instance is maintained as a separate layer, including multiple instances belonging to the same class.

### 4. Semantic Scene Segmentation

Mask2Former with a Swin-Large backbone performs semantic scene segmentation.

It identifies broader scene regions such as:

- Buildings
- Sky
- Roads
- Sidewalks
- Signboards
- Other semantic categories

### 5. Semantic Grouping

YOLO26x instance detections and Mask2Former semantic regions are combined.

YOLO detections take priority for object classes already detected by the instance segmentation model. Corresponding Mask2Former classes are suppressed to prevent duplicate layers.

Mask2Former supplies the remaining semantic scene regions.

### 6. Mask Boundary Refinement

Existing segmentation masks are refined using OpenCV's GrabCut algorithm.

The original RGB image guides boundary refinement using local image colour information.

Refinement is applied to the existing masks without running another large neural network or intentionally changing the number of detected instances.

### 7. Depth Ordering

The median depth value within each foreground mask is calculated.

Layers are sorted from near to far using the estimated depth values.

### 8. RGBA Layer Generation

Each foreground mask is converted into an individual RGBA image.

- RGB channels retain the corresponding pixels from the original image.
- The alpha channel represents the segmentation mask.
- Pixels outside the mask are transparent.

Each object and semantic scene region is saved as a separate PNG layer.

### 9. Image Compositing

The generated foreground RGBA layers are composited over the original RGB image.

Layers are applied in reverse depth order (far to near) to produce the reconstructed image.

A separate `background.png` layer is not generated.

### 10. Reconstruction Evaluation

The reconstructed image is compared with the original processed image using:

- Mean Absolute Error (MAE).
- Mean Squared Error (MSE).

These metrics measure pixel-level reconstruction differences and do not directly evaluate segmentation or depth accuracy.

### 11. Manifest and Metadata Generation

A JSON manifest records:

- Input image dimensions.
- Models used.
- Processing metrics.
- Layer filenames.
- Object classes and instance IDs.
- Segmentation source.
- Confidence scores, where available.
- Estimated depth values.
- Depth ranks and processing order.

### 12. ZIP Generation

All generated output files are packaged into a ZIP archive for convenient access.

## 📂 Output Structure

The application generates output files inside:

```text
outputs/
└── <image_name>/
    ├── layers/
    │   ├── 01_person_1.png
    │   ├── 02_car_1.png
    │   ├── 03_building_1.png
    │   └── ...
    │
    ├── metadata/
    │   └── processing_info.json
    │
    ├── reconstructed.png
    ├── manifest.json
    └── <image_name>_results.zip
```

**Output descriptions:**

- `layers/`: Individual transparent RGBA foreground layers.
- `metadata/processing_info.json`: Processing metadata.
- `reconstructed.png`: Final composited image.
- `manifest.json`: Layer information, model details and processing metrics.
- `<image_name>_results.zip`: Archive containing the generated results.

No separate background layer is generated.

## ⚠️ Limitations

**1. Monocular Depth Estimation**

Depth estimation from a single RGB image has inherent limitations. Estimated distances may not perfectly correspond to actual physical distances, and depth ordering can be incorrect in some scenes.

**2. Instance Segmentation Accuracy**

YOLO26x-seg performance depends on its pretrained capabilities, image quality, object visibility and detection confidence.

Objects that are small, partially occluded or visually ambiguous may not be detected correctly.

**3. Semantic Segmentation Accuracy**

Mask2Former generates semantic scene regions rather than distinct instance masks for every object. Its output depends on the pretrained ADE20K label categories.

**4. Mask Boundary Refinement**

GrabCut uses image colour and local boundary information to refine existing masks. It does not guarantee improved boundaries in every case and may struggle with overlapping objects, similar colours, thin structures and complex edges.

**5. Occlusion and Hidden Regions**

The project generates layers using visible pixels from the original image. It does not reconstruct hidden portions of objects or hallucinate content behind foreground objects.

**6. Image Reconstruction**

The reconstruction uses the original image as its base and overlays the generated foreground layers. Therefore, low MAE and MSE values do not necessarily indicate accurate segmentation or depth estimation.

**7. Hardware Requirements**

YOLO26x-seg, YOLO26x-depth and Mask2Former Swin-Large are computationally demanding models. GPU memory limitations may affect inference speed and require sequential model loading and memory management.

## 🔧 Troubleshooting Common Errors

| Error | Possible Cause | Solution |
|---|---|---|
| `RuntimeError: Model initialization failed` | Missing or corrupted model weights | Verify the model paths and checkpoint files. |
| `CUDA out of memory` | Insufficient GPU memory | Close other GPU applications and ensure models are released between inference stages. |
| `FileNotFoundError` | Incorrect input image or model path | Check the file location and configuration. |
| Mask2Former checkpoint download failure | Network or Hugging Face access issue | Check internet connectivity and retry checkpoint loading. |
| `Image and mask dimensions must match` | Inconsistent image and mask resolutions | Verify preprocessing and segmentation output dimensions. |
| `IOError: Error saving image` | File permission or storage issue | Check write permissions for the `outputs/` directory. |
| Poor segmentation boundaries | Model prediction or GrabCut refinement limitations | Inspect the original and refined masks and adjust refinement parameters if necessary. |
| Incorrect depth ordering | Depth estimation inaccuracies | Inspect the depth map and individual layer depth values. |

## 📌 Technologies Used

- Python
- PyTorch
- Ultralytics YOLO26
- Hugging Face Transformers
- Mask2Former
- OpenCV
- NumPy
- Pillow (PIL)
- Streamlit

## 📄 Project Status

The application implements an end-to-end layered image representation pipeline using pretrained instance segmentation, monocular depth estimation and semantic segmentation models.

The generated output consists of individual foreground RGBA layers, depth ordering information, a reconstructed image and processing metadata.