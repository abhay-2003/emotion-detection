import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model
from utils import preprocess_image, load_labels

# =========================
# PATHS
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models/emotion_model.h5")

# =========================
# LOAD MODEL & LABELS
# =========================
model = load_model(MODEL_PATH)
labels = load_labels()

# =========================
# INPUT IMAGE PATH
# =========================
image_path = input("Enter image path: ")

if not os.path.exists(image_path):
    print("❌ Image not found")
    exit()

# =========================
# LOAD IMAGE
# =========================
image = cv2.imread(image_path)

if image is None:
    print("❌ Failed to load image")
    exit()

# =========================
# PREPROCESS
# =========================
processed = preprocess_image(image)

# =========================
# PREDICT
# =========================
preds = model.predict(processed)
class_id = np.argmax(preds)
confidence = np.max(preds)

emotion = labels[class_id]

print(f"\n🎯 Prediction: {emotion}")
print(f"Confidence: {confidence*100:.2f}%")

# =========================
# SHOW IMAGE
# =========================
cv2.putText(image, f"{emotion} ({confidence*100:.1f}%)",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0,255,0), 2)

cv2.imshow("Prediction", image)
cv2.waitKey(0)
cv2.destroyAllWindows()