# 😊 Real-Time Emotion Detection System

A deep learning-based web application that detects human emotions from facial expressions in real time. The system uses computer vision and a fine-tuned CNN model to classify emotions such as Happy, Sad, Angry, Neutral, and more.

---

## 🚀 Live Demo
👉 *(Add your deployed Streamlit link here)*  
Example: https://your-app.streamlit.app

---

## 📌 Features

- 🎥 Real-time emotion detection using webcam (local)
- 📷 Image upload-based emotion prediction (web app)
- 🧠 Deep learning model (MobileNetV2 fine-tuned)
- 📊 Emotion analytics dashboard:
  - Emotion distribution
  - Timeline tracking
  - Dominant emotion detection
- 🎭 Emoji-based visual feedback
- 💡 AI-based insights (mood interpretation)

---

## 🧠 Tech Stack

- **Frontend:** Streamlit  
- **Backend:** Python  
- **Deep Learning:** TensorFlow / Keras  
- **Computer Vision:** OpenCV  
- **Data Processing:** NumPy, Pandas  

---

## 📂 Project Structure
emotion-detection/
│
├── app.py
├── requirements.txt
├── .gitignore
│
├── models/
│ ├── emotion_model.h5
│ └── class_indices.json
│
├── dataset/ (ignored in git)
│
├── src/
│ ├── train.py
│ ├── realtime.py
│ ├── predict.py
│ └── utils.py
│
└── haarcascade_frontalface_default.xml



---

## ⚙️ Installation & Setup

### 1. Clone Repository

```bash
git https://github.com/abhay-2003/emotion-detection.git
cd emotion-detection