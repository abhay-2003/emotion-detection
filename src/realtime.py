import cv2
import numpy as np
import json
from collections import deque
from tensorflow.keras.models import load_model

# =========================
# 📁 PATHS
# =========================
MODEL_PATH = "models/emotion_model.h5"
CLASS_MAP_PATH = "models/class_indices.json"
FACE_CASCADE_PATH = "haarcascade_frontalface_default.xml"

# =========================
# LOAD MODEL & LABELS
# =========================
model = load_model(MODEL_PATH)

with open(CLASS_MAP_PATH, "r") as f:
    class_indices = json.load(f)

# Reverse mapping
labels = {v: k for k, v in class_indices.items()}

# =========================
# FACE DETECTOR
# =========================
face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

# =========================
# SMOOTHING BUFFER
# =========================
emotion_buffer = deque(maxlen=10)

# =========================
# START CAMERA
# =========================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Cannot access camera")
    exit()

print("🎥 Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        # Preprocess
        face = cv2.resize(face, (96, 96))
        face = face / 255.0
        face = np.reshape(face, (1, 96, 96, 3))

        # Prediction
        preds = model.predict(face, verbose=0)
        class_id = np.argmax(preds)
        confidence = np.max(preds)

        emotion_buffer.append(class_id)

        # Smooth prediction
        smooth_class = max(set(emotion_buffer), key=emotion_buffer.count)

        emotion = labels[smooth_class]

        # Display text
        text = f"{emotion} ({confidence*100:.1f}%)"

        # Draw rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        # Put text
        cv2.putText(frame, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()