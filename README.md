# MSBA 503 Take-Home: Comparing Deep Learning Object Detectors

This project compares three pretrained computer-vision object detection models on a set of online images. It also extracts extra image features that don't come from object detection.

| Model | Architecture | Source |
|---|---|---|
| **YOLOv8n** | One-stage CNN (nano) | Ultralytics |
| **YOLO11n** | One-stage CNN (nano, newer generation) | Ultralytics |
| **RT-DETR-L** | Real-time detection transformer | Ultralytics (Baidu RT-DETR) |

All three were pretrained on the **COCO** dataset, which has 80 classes (person, car, dog, bird, etc.).

## What the notebook does
1. **Downloads 13 public sample images** from GitHub-hosted repos (Darknet, Ultralytics and OpenCV samples).
2. **Runs each model on each image** with a 0.25 confidence threshold and records:
   - inference time (ms)
   - number and type of objects detected
   - average and maximum confidence
3. **Summarizes and charts** the results for each model (`model_summary.csv`, `model_comparison.png`).
4. **Part A(ii): extracts other features**:
   - dominant colors (K-Means)
   - brightness and sharpness (variance of the Laplacian)
   - frontal faces (OpenCV Haar cascade)
   - text (Tesseract OCR)

## Results (CPU run)
| Model | Avg time (ms) | Total objects | Avg confidence | Unique classes |
|---|---|---|---|---|
| YOLOv8n | 67 | 57 | 0.684 | 15 |
| YOLO11n | 60 | 58 | 0.716 | 14 |
| RT-DETR-L | 752 | 112 | 0.684 | 28 |

- **RT-DETR** finds about 2x more objects, especially small background ones, but runs about 11x slower and adds false positives.
- **YOLO11n** is the best trade-off between speed and accuracy.

## Images to use
The notebook downloads its images automatically, so the images are **not** stored in this repo. To use your own:
- **How many:** at least **10 images**. 10-15 works well, and runtime is about 1 second per image for all three models on a laptop CPU.
- **Type:** `.jpg` or `.png` photos of everyday scenes that contain **COCO object classes**, such as people, vehicles, animals, sports equipment, food or furniture.
- **Variety:** mix easy images (one clear object) with hard ones (crowds, small or distant objects, clutter, poor lighting). Also include one image with **visible text** to test OCR, and a few with **frontal faces** to test the face detector.
- **Size:** any resolution works, because the models resize to 640 px. Very large images (over 4000 px) just take longer to load.
- **How:** add filenames and URLs to the `IMAGE_URLS` dictionary in Section 2, or drop files into the `images/` folder and edit `image_paths`.

## How to run
```bash
git clone https://github.com/amassa96/msba503-object-detection.git
cd msba503-object-detection
pip install ultralytics opencv-python~=4.10 pytesseract scikit-learn pandas matplotlib jupyter
brew install tesseract        # macOS. On Windows, install from UB-Mannheim/tesseract
jupyter notebook MSBA503_Object_Detection.ipynb
```
OpenCV is pinned to 4.x because OpenCV 5 removed the Haar cascade face detector (`cv2.CascadeClassifier`) used in Part A(ii).

Run all cells. Model weights (about 70 MB total) download automatically on the first run. No GPU is needed.

## Files
- `MSBA503_Object_Detection.ipynb`: commented code with all printed outputs
- `model_summary.csv`, `per_image_results.csv`, `extra_features.csv`: result tables
- `model_comparison.png`, `bus_detections.png`: charts

## Acknowledgments
- Code drafted with assistance from Claude (Anthropic) and reviewed by the author.
- Models and weights from [Ultralytics](https://github.com/ultralytics/ultralytics).
- Sample images from [pjreddie/darknet](https://github.com/pjreddie/darknet), [ultralytics/assets](https://github.com/ultralytics/assets) and [opencv/opencv](https://github.com/opencv/opencv).
