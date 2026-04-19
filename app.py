import streamlit as st
import cv2
import numpy as np
import os
import json
import pandas as pd
from tensorflow.keras.models import load_model
from collections import deque, Counter
import time

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Emotion AI", page_icon="😊", layout="wide")

# =========================
# CUSTOM CSS
# =========================
st.markdown("""
<style>
.title {
    font-size: 45px;
    font-weight: bold;
    color: #00C9A7;
}
.subtitle {
    font-size:18px;
    color: #aaa;
}
.card {
    padding: 20px;
    border-radius: 15px;
    background: linear-gradient(135deg, #1f1f1f, #2c2c2c);
    box-shadow: 0px 4px 15px rgba(0,0,0,0.4);
    text-align: center;
}
.metric {
    font-size: 30px;
    font-weight: bold;
    color: #00C9A7;
}
</style>
""", unsafe_allow_html=True)

# =========================
# PATHS
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models/emotion_model.h5")
CLASS_MAP_PATH = os.path.join(BASE_DIR, "models/class_indices.json")
FACE_CASCADE_PATH = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model_cached():
    return load_model(MODEL_PATH)

model = load_model_cached()

# =========================
# LOAD LABELS
# =========================
with open(CLASS_MAP_PATH) as f:
    class_indices = json.load(f)

labels = {v: k for k, v in class_indices.items()}

# =========================
# EMOJI MAP
# =========================
emoji_map = {
    "happy": "😄",
    "sad": "😢",
    "angry": "😠",
    "surprise": "😲",
    "fear": "😨",
    "disgust": "🤢",
    "neutral": "😐"
}

# =========================
# PREPROCESS
# =========================
def preprocess(face):
    face = cv2.resize(face, (96, 96))
    face = face / 255.0
    return np.reshape(face, (1, 96, 96, 3))

# =========================
# FACE DETECTOR
# =========================
face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

# =========================
# HEADER
# =========================
st.markdown('<div class="title">😊 Emotion Detection AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Real-time emotion recognition using deep learning</div>', unsafe_allow_html=True)

# =========================
# SIDEBAR
# =========================
mode = st.sidebar.radio("Select Mode", ["📷 Image", "🎥 Webcam"])

# =========================
# IMAGE MODE
# =========================
if mode == "📷 Image":

    uploaded = st.file_uploader("Upload Image", type=["jpg","png","jpeg"])

    if uploaded:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        col1, col2 = st.columns(2)

        for (x,y,w,h) in faces:
            face = image[y:y+h, x:x+w]
            pred = model.predict(preprocess(face), verbose=0)

            class_id = np.argmax(pred)
            conf = np.max(pred)

            emotion = labels[class_id]
            emoji = emoji_map.get(emotion.lower(), "")

            cv2.rectangle(image,(x,y),(x+w,y+h),(0,255,0),2)
            cv2.putText(image,f"{emotion}",(x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,0),2)

        with col1:
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        with col2:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown(f"<div class='metric'>{emoji} {emotion}</div>", unsafe_allow_html=True)
            st.write(f"Confidence: {conf*100:.2f}%")
            st.markdown('</div>', unsafe_allow_html=True)

# =========================
# WEBCAM MODE
# =========================
elif mode == "🎥 Webcam":

    if "run" not in st.session_state:
        st.session_state.run = False

    if "history" not in st.session_state:
        st.session_state.history = []

    col1, col2 = st.columns(2)

    with col1:
        if st.button("▶ Start Camera"):
            st.session_state.run = True

    with col2:
        if st.button("⏹ Stop Camera"):
            st.session_state.run = False

    FRAME = st.image([])
    stats1, stats2 = st.columns(2)

    cap = cv2.VideoCapture(0)
    buffer = deque(maxlen=20)

    while st.session_state.run:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray,1.3,5)

        for (x,y,w,h) in faces:
            face = frame[y:y+h, x:x+w]

            pred = model.predict(preprocess(face), verbose=0)
            class_id = np.argmax(pred)
            conf = np.max(pred)

            buffer.append(class_id)
            st.session_state.history.append(class_id)

            smooth = max(set(buffer), key=buffer.count)
            emotion = labels[smooth]
            emoji = emoji_map.get(emotion.lower(), "")

            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
            cv2.putText(frame,f"{emotion}",(x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,0),2)

        FRAME.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # =========================
        # ANALYTICS
        # =========================
        if len(st.session_state.history) > 10:

            counts = Counter(st.session_state.history)

            df = pd.DataFrame.from_dict(counts, orient='index', columns=['count'])
            df.index = [labels[i] for i in df.index]

            dominant = df['count'].idxmax()

            with stats1:
                st.subheader("📊 Emotion Distribution")
                st.bar_chart(df)

            with stats2:
                st.subheader("📈 Emotion Timeline")
                timeline = [labels[i] for i in st.session_state.history[-20:]]
                st.line_chart(pd.Series(timeline).astype("category").cat.codes)

            st.markdown("### 🧠 AI Insight")

            if dominant == "happy":
                st.success("You seem happy and positive 😄")
            elif dominant == "sad":
                st.warning("You look a bit sad. Take a break 💙")
            elif dominant == "angry":
                st.error("You seem stressed. Relax a bit 😌")
            elif dominant == "neutral":
                st.info("You look calm and neutral 😐")
            else:
                st.write(f"Detected emotion: {dominant}")

        time.sleep(0.03)

    cap.release()