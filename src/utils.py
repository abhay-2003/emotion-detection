import cv2
import numpy as np
import json
import os

# =========================
# 📁 PATHS
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASS_MAP_PATH = os.path.join(BASE_DIR, "models/class_indices.json")

# =========================
# LOAD CLASS LABELS
# =========================
def load_labels():
    with open(CLASS_MAP_PATH, "r") as f:
        class_indices = json.load(f)
    labels = {v: k for k, v in class_indices.items()}
    return labels

# =========================
# PREPROCESS IMAGE
# =========================
def preprocess_image(image):
    image = cv2.resize(image, (96, 96))
    image = image / 255.0
    image = np.reshape(image, (1, 96, 96, 3))
    return image

# =========================
# DRAW TEXT ON FRAME
# =========================
def draw_label(frame, text, x, y):
    cv2.putText(frame, text, (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 255, 0), 2)