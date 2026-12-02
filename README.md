# 🧱 Tile Defect Detection Using Deep Learning

**An AI-powered computer vision system for automated ceramic tile inspection using EfficientNet-B0, YOLOv8, OpenCV, and Flask.**

The project combines image-level defect classification and bounding-box-based defect localisation through a web-based inspection interface.

---

## ✨ Features

- 🔍 **Tile Classification:** EfficientNet-B0 for image-level defect classification.
- 🎯 **Defect Detection:** YOLOv8 for detecting and localising visible cracks and defects.
- 🖼️ **Image Processing:** RGB, grayscale, CLAHE, and edge-based experiments.
- 📂 **Batch Inspection:** Folder-based image upload and processing interface.
- 🌡️ **Anomaly Analysis:** Anomaly scores, rankings, and heatmap visualisations.
- 🌐 **Web Interface:** Flask backend with HTML-based frontend.
- 🏷️ **Dataset Annotation:** Roboflow-based dataset organisation and annotation workflow.

---

## 🧠 Models

| Model | Purpose | Output |
|---|---|---|
| EfficientNet-B0 | Tile classification | Image-level class prediction |
| YOLOv8 | Defect detection | Bounding boxes and confidence scores |

### 1. EfficientNet-B0 — Classification

**Weights:** `models/tile_efficientnet_b0.pth`

- Processes tile images resized to `224 × 224`.
- Uses trained weights to predict the image-level class.
- Supports experiments with RGB, grayscale, CLAHE, and edge-based preprocessing.

### 2. YOLOv8 — Defect Localisation

**Weights:** `models/yolo_tile_defect.pt`

- Detects visible crack/defect regions.
- Generates bounding boxes and confidence scores.
- Supports visualisation of predicted defect locations.

> **Note:** Classification identifies the overall image category, whereas object detection identifies approximate defect locations. Bounding boxes do not represent pixel-level crack segmentation.

---

## 🏗️ System Architecture

```text
                  USER
                   |
                   v
             HTML FRONTEND
             /           \
            v             v
      Single Image     Folder Upload
             \           /
              v         v
              FLASK API
                  |
          IMAGE PROCESSING
                  |
             MODEL INFERENCE
              /         \
             v           v
       EfficientNet-B0   YOLOv8
       Classification   Detection
             \           /
              v         v
           RESULT PROCESSING
                  |
                  v
           VISUAL RESULTS
                  |
                  v
            FRONTEND DISPLAY
```

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Deep Learning | PyTorch, TorchVision |
| Classification | EfficientNet-B0 |
| Object Detection | YOLOv8 |
| Computer Vision | OpenCV |
| Image Processing | Pillow, NumPy |
| Backend | Flask, Flask-CORS |
| Frontend | HTML, CSS, JavaScript |
| Dataset & Annotation | Roboflow |

---

## 📂 Project Structure

```text
Tile-Defect-Detection/
│
├── app.py
├── requirements.txt
├── .gitignore
│
├── frontend/
│   ├── index.html
│   └── index_folder_upload.html
│
├── models/
│   ├── tile_efficientnet_b0.pth
│   └── yolo_tile_defect.pt
│
├── binary_dataset/
├── dataset/
├── dataset_grayscale/
├── roboflow_dataset/
│
├── yolo_crack_dataset/
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
│
├── tile_classification-yolov8/
│   ├── train/
│   ├── valid/
│   ├── data.yaml
│   ├── README.dataset.txt
│   ├── README.roboflow.txt
│   └── yolov8n.pt
│
├── results/
│   ├── heatmaps/
│   ├── anomaly_ranking.csv
│   └── anomaly_scores.csv
│
├── contact_sheets/
│
├── grayscale_test.py
├── grid_anomaly.py
├── inspect_dataset.py
├── label_dataset.py
├── label_images.py
├── make_contact_sheets.py
├── prepare_dataset.py
├── select_dataset.py
├── test_model.py
└── train_model.py
```

### 📑 Important Files

| File | Description |
|---|---|
| `app.py` | Flask application and model integration |
| `train_model.py` | Classification model training workflow |
| `test_model.py` | Model testing utility |
| `inspect_dataset.py` | Dataset inspection |
| `prepare_dataset.py` | Dataset preparation utility |
| `select_dataset.py` | Dataset selection utility |
| `label_dataset.py` | Dataset labelling workflow |
| `label_images.py` | Image labelling utility |
| `make_contact_sheets.py` | Generates contact sheets |
| `grayscale_test.py` | Grayscale preprocessing experiments |
| `grid_anomaly.py` | Grid-based anomaly analysis |
| `frontend/index.html` | Individual image upload interface |
| `frontend/index_folder_upload.html` | Folder upload interface |

---

## 📊 Dataset & Results

The project uses multiple dataset representations for classification and object detection.

| Directory | Purpose |
|---|---|
| `roboflow_dataset/` | Roboflow-exported dataset |
| `dataset/` | Organised tile classification images |
| `binary_dataset/` | Defect/plain image organisation |
| `yolo_crack_dataset/` | Locally organised crack-detection dataset |
| `tile_classification-yolov8/` | YOLO-format dataset export |

**Results directory:**

- `anomaly_scores.csv` — Stored anomaly scores.
- `anomaly_ranking.csv` — Anomaly ranking results.
- `heatmaps/` — Generated heatmap visualisations.

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/Sruti2402/Tile-Defect-Detection.git
cd Tile-Defect-Detection
```

### 2. Create a virtual environment

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify model weights

Ensure both trained model files exist:

```text
models/
├── tile_efficientnet_b0.pth
└── yolo_tile_defect.pt
```

### 5. Run the application

```bash
python app.py
```

Open the application in your browser:

```text
http://127.0.0.1:5000
```

---

## 🚀 Application Workflow

**Individual Image Inspection**

1. Open the individual-image interface.
2. Upload a tile image.
3. Submit the image for processing.
4. Review the generated prediction and visual output.

**Folder-Based Inspection**

1. Open the folder-upload interface.
2. Select a folder containing tile images.
3. Submit the images for processing.
4. Review the available inspection results.

---

## 🔬 Development Status

The project currently explores two complementary deep-learning approaches:

- **Classification:** EfficientNet-B0 provides image-level predictions.
- **Detection:** YOLOv8 identifies approximate defect locations.

Further development is focused on improving crack localisation, particularly for thin and irregular cracks that may be missed by the detector.

Potential improvements include:

- Improving annotation quality and dataset diversity.
- Reducing false positives and missed detections.
- Evaluating precision, recall, and mAP.
- Improving small-crack detection.
- Exploring segmentation for more accurate crack boundaries.
- Improving batch-processing and result visualisation.

> Model performance should be evaluated on independent held-out test data. Strong classification results do not necessarily imply strong defect-localisation performance.

---

## 👩‍💻 Author

**Srutilaya Rajaraman**

[GitHub](https://github.com/Sruti2402)

---

⭐ *Exploring deep learning and computer vision for automated ceramic tile quality inspection.*
