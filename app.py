import csv
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image
from torch import nn
from torchvision import models, transforms
from ultralytics import YOLO


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "tile_efficientnet_b0.pth"
YOLO_MODEL_PATH = ROOT_DIR / "models" / "yolo_tile_defect.pt"
ANOMALY_CSV = ROOT_DIR / "results" / "anomaly_scores.csv"

IMAGE_SIZE = 224
HOST = "0.0.0.0"
PORT = 5000
PREPROCESSING_METHODS = ("rgb", "grayscale", "clahe", "edge")

app = Flask(__name__)
CORS(app)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}\nTrain the model first."
    )

checkpoint = torch.load(MODEL_PATH, map_location=device)
classes = checkpoint["classes"]
model = models.efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)
anomaly_scores = {}


def load_anomaly_scores():
    if not ANOMALY_CSV.is_file():
        print(f"\nAnomaly CSV not found: {ANOMALY_CSV}")
        print("Anomaly score lookup disabled.")
        return

    try:
        with ANOMALY_CSV.open("r", newline="", encoding="utf-8-sig") as csv_file:
            reader = csv.DictReader(csv_file)
            if not reader.fieldnames:
                print(f"Could not load anomaly CSV: no header in {ANOMALY_CSV}")
                return

            filename_columns = {
                name.lower(): name
                for name in ("filename", "file", "image", "image_name", "name", "path")
            }
            score_columns = {
                name.lower(): name
                for name in (
                    "anomaly_score",
                    "mean_anomaly",
                    "score",
                    "anomaly",
                    "distance",
                    "anomaly_score_normalized",
                )
            }
            filename_column = next(
                (filename_columns[name] for name in filename_columns if name in {
                    field.lower() for field in reader.fieldnames
                }),
                None,
            )
            score_column = next(
                (score_columns[name] for name in score_columns if name in {
                    field.lower() for field in reader.fieldnames
                }),
                None,
            )
            if filename_column is None or score_column is None:
                print(f"Could not load anomaly CSV: unexpected columns {reader.fieldnames}")
                return

            actual_columns = {field.lower(): field for field in reader.fieldnames}
            filename_column = actual_columns[filename_column.lower()]
            score_column = actual_columns[score_column.lower()]

            for row in reader:
                filename = os.path.basename(row.get(filename_column, "").strip())
                try:
                    score = float(row.get(score_column, ""))
                except (TypeError, ValueError):
                    continue
                if filename:
                    anomaly_scores[filename] = score

        print(f"Anomaly scores loaded: {len(anomaly_scores)}")
    except (OSError, csv.Error, UnicodeError) as error:
        print(f"Could not load anomaly CSV: {error}")


def get_anomaly_score(filename):
    if not ANOMALY_CSV.is_file():
        return {
            "available": False,
            "score": None,
            "message": "Anomaly score file is not available.",
        }

    score = anomaly_scores.get(os.path.basename(filename))
    if score is None:
        return {
            "available": False,
            "score": None,
            "message": "No precomputed anomaly score exists for this image.",
        }

    return {
        "available": True,
        "score": round(float(score), 6),
        "source": str(ANOMALY_CSV.relative_to(ROOT_DIR)),
    }


def anomaly_level(score):
    return "Available" if score is not None else "Unavailable"


def preprocess_image(image, method):
    if method == "rgb":
        processed = image
    elif method == "grayscale":
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        processed = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    elif method == "clahe":
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        processed = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    elif method == "edge":
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        processed = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    else:
        raise ValueError(f"Unknown preprocessing method: {method}")

    resized = cv2.resize(processed, (IMAGE_SIZE, IMAGE_SIZE))
    tensor = transforms.ToTensor()(Image.fromarray(resized))
    return normalize(tensor).unsqueeze(0)


def merge_crack_detections(detections, image_shape):
    if len(detections) < 2:
        return detections

    height, width = image_shape[:2]
    max_gap = max(12.0, min(height, width) * 0.015)
    groups = []

    for detection in detections:
        x1, y1, x2, y2 = detection["box"].values()
        matching_groups = []
        for index, group in enumerate(groups):
            for item in group:
                gx1, gy1, gx2, gy2 = item["box"].values()
                horizontal_gap = max(gx1 - x2, x1 - gx2, 0)
                vertical_gap = max(gy1 - y2, y1 - gy2, 0)
                if horizontal_gap <= max_gap and vertical_gap <= max_gap:
                    matching_groups.append(index)
                    break

        if not matching_groups:
            groups.append([detection])
        else:
            first = matching_groups[0]
            groups[first].append(detection)
            for index in reversed(matching_groups[1:]):
                groups[first].extend(groups.pop(index))

    merged = []
    for group in groups:
        if len(group) == 1:
            merged.append(group[0])
            continue
        boxes = [item["box"] for item in group]
        strongest = max(group, key=lambda item: item["confidence"])
        merged.append(
            {
                "label": strongest["label"],
                "class_id": strongest["class_id"],
                "confidence": round(max(item["confidence"] for item in group), 2),
                "box": {
                    "x1": round(min(box["x1"] for box in boxes), 2),
                    "y1": round(min(box["y1"] for box in boxes), 2),
                    "x2": round(max(box["x2"] for box in boxes), 2),
                    "y2": round(max(box["y2"] for box in boxes), 2),
                },
                "parts": len(group),
            }
        )
    return merged


def load_crack_model():
    if not YOLO_MODEL_PATH.is_file():
        print(f"\nYOLO crack model not found: {YOLO_MODEL_PATH}")
        print("Crack localization will be unavailable.")
        return None
    try:
        print("\nLoading YOLO crack model...")
        loaded_model = YOLO(str(YOLO_MODEL_PATH))
        print("YOLO crack model loaded successfully.")
        return loaded_model
    except Exception as error:
        print(f"YOLO crack model could not be loaded: {error}")
        return None


crack_model = load_crack_model()
load_anomaly_scores()


def detect_crack(image, method="detection"):
    if crack_model is None:
        return {
            "available": False,
            "detected": False,
            "count": 0,
            "label": "NO CRACK",
            "confidence": 0,
            "detections": [],
        }

    results = crack_model.predict(source=image, verbose=False)
    detections = []
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            class_id = int(box.cls.item())
            raw_label = str(result.names.get(class_id, class_id))
            confidence = float(box.conf.item()) * 100
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            if "edgecrack_minor" in raw_label.lower():
                continue

            label = (
                "Edge Crack Major"
                if raw_label.lower() == "edgecrack_major"
                else raw_label.replace("_", " ").title()
            )
            detections.append(
                {
                    "label": label,
                    "class_id": class_id,
                    "confidence": round(confidence, 2),
                    "box": {
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2),
                    },
                }
            )

    detections = merge_crack_detections(detections, image.shape)
    strongest = max(detections, key=lambda item: item["confidence"], default=None)
    return {
        "available": True,
        "detected": bool(detections),
        "count": len(detections),
        "label": strongest["label"] if strongest else "NO CRACK",
        "confidence": strongest["confidence"] if strongest else 0,
        "detections": detections,
    }


@app.get("/")
def home():
    return jsonify(
        {
            "status": "online",
            "model": "EfficientNet-B0",
            "classes": classes,
            "preprocessing_methods": list(PREPROCESSING_METHODS),
            "crack_detection": crack_model is not None,
            "anomaly_score": len(anomaly_scores),
        }
    )


@app.get("/health")
def health():
    return jsonify(
        {
            "status": "healthy",
            "device": str(device),
            "classification_model": True,
            "crack_model": crack_model is not None,
            "anomaly_scores_loaded": len(anomaly_scores),
            "classes": classes,
        }
    )


@app.get("/methods")
def methods():
    return jsonify(
        {
            "methods": [
                {
                    "id": "rgb",
                    "name": "EfficientNet-B0 - RGB",
                    "description": "Original RGB image.",
                },
                {
                    "id": "grayscale",
                    "name": "EfficientNet-B0 - Grayscale",
                    "description": "Grayscale image converted to 3 channels.",
                },
                {
                    "id": "clahe",
                    "name": "EfficientNet-B0 - CLAHE Grayscale",
                    "description": "Grayscale with CLAHE contrast enhancement.",
                },
                {
                    "id": "edge",
                    "name": "EfficientNet-B0 - Edge Detection",
                    "description": "Canny edge representation.",
                },
            ]
        }
    )


@app.post("/predict")
def predict():
    uploaded_file = request.files.get("image")
    if uploaded_file is None:
        return jsonify({"success": False, "error": "No image provided."}), 400
    if not uploaded_file.filename:
        return jsonify({"success": False, "error": "No image selected."}), 400

    model_type = request.form.get("model", "efficientnet").lower()
    method = request.form.get("method", "rgb").lower()
    if model_type not in {"efficientnet", "yolo"}:
        return jsonify(
            {
                "success": False,
                "error": f"Invalid model: {model_type}",
                "valid_models": ["efficientnet", "yolo"],
            }
        ), 400
    valid_methods = {"detection"} if model_type == "yolo" else set(PREPROCESSING_METHODS)
    if method not in valid_methods:
        return jsonify(
            {
                "success": False,
                "error": f"Invalid preprocessing method: {method}",
                "valid_methods": sorted(valid_methods),
            }
        ), 400

    try:
        image = np.asarray(Image.open(uploaded_file.stream).convert("RGB"))
        crack_result = detect_crack(image, method)
        anomaly_result = get_anomaly_score(uploaded_file.filename)
        anomaly_result["level"] = anomaly_level(
            anomaly_result.get("score") if anomaly_result["available"] else None
        )

        if model_type == "yolo":
            response = {
                "success": True,
                "image": uploaded_file.filename,
                "model": {"id": "yolo", "name": "YOLOv8", "task": "Object Detection"},
                "method": method,
                "crack_detection": crack_result,
                "classification": {
                    "available": False,
                    "model": "YOLOv8",
                    "prediction": "Unavailable",
                    "confidence": None,
                    "probabilities": {},
                },
                "anomaly": {
                    "score": None,
                    "available": False,
                    "level": "Unavailable",
                    "message": "Anomaly score not used with YOLO.",
                },
            }
        else:
            input_tensor = preprocess_image(image, method).to(device)
            with torch.no_grad():
                probabilities_tensor = torch.softmax(model(input_tensor), dim=1)[0]
            confidence_tensor, predicted_index_tensor = torch.max(probabilities_tensor, dim=0)
            predicted_index = int(predicted_index_tensor.item())
            predicted_class = classes[predicted_index]
            probabilities = {
                class_name: round(float(probability.item()) * 100, 2)
                for class_name, probability in zip(classes, probabilities_tensor)
            }
            response = {
                "success": True,
                "image": uploaded_file.filename,
                "model": {"id": "efficientnet", "name": "EfficientNet-B0"},
                "method": method,
                "preprocessing": method,
                "crack_detection": crack_result,
                "classification": {
                    "available": True,
                    "model": "EfficientNet-B0",
                    "prediction": predicted_class,
                    "confidence": round(float(confidence_tensor.item()) * 100, 2),
                    "probabilities": probabilities,
                },
                "anomaly": anomaly_result,
            }
        return jsonify(response)
    except Exception as error:
        print(f"\nPrediction error: {error}")
        return jsonify({"success": False, "error": str(error)}), 500


if __name__ == "__main__":
    print(f"Starting Tile Defect API at http://127.0.0.1:{PORT}")
    print(f"Prediction endpoint: http://127.0.0.1:{PORT}/predict")
    print(f"Classification model: {MODEL_PATH}")
    print(f"Crack detector: {YOLO_MODEL_PATH if crack_model is not None else 'unavailable'}")
    print(f"Anomaly scores loaded: {len(anomaly_scores)}")
    app.run(host=HOST, port=PORT, debug=False, use_reloader=False)
