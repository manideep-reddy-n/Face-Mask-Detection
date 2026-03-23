# 😷 Face Mask Detection using CNN (MobileNetV2) and OpenCV

A real-time face mask detection system that identifies whether a person is wearing a mask or not using a deep learning model and webcam feed.

---

## 📌 Project Overview

This project uses a Convolutional Neural Network (CNN) with MobileNetV2 (Transfer Learning) to classify faces as:

* Mask
* No Mask

OpenCV is used for real-time face detection and webcam integration.

---

## 🚀 Features

* Real-time face mask detection using webcam
* Deep learning-based classification
* Face detection using Haar Cascade
* Lightweight and fast MobileNetV2 model
* Works on CPU (no GPU required)

---

## 🛠️ Technologies Used

* Python
* TensorFlow / Keras
* OpenCV
* NumPy
* Scikit-learn
* CNN (MobileNetV2)

---

## 📂 Project Structure

FaceMaskDetection
│
├── dataset
│   ├── with_mask
│   └── without_mask
│
├── models
│   └── mask_detector.h5
│
├── train_model.py
├── detect_mask_video.py
└── README.md

---

## 📊 Dataset

Dataset from Kaggle:
https://www.kaggle.com/datasets/omkargurav/face-mask-dataset

After downloading, place images inside:

dataset/
├── with_mask/
├── without_mask/

---

## ⚙️ Installation

python -m venv venv
venv\Scripts\activate
pip install tensorflow opencv-python numpy matplotlib scikit-learn

---

## ▶️ How to Run

Train model:
python train_model.py

Run detection:
python detect_mask_video.py

Press Q to exit

---

## 🧠 How It Works

1. Webcam captures frames
2. OpenCV detects faces
3. CNN predicts mask or no mask
4. Output is displayed

---

## ⚠️ Limitations

* Accuracy drops with multiple people
* Sensitive to lighting
* Haar Cascade is basic detector

---

## 🔥 Future Improvements

* Use YOLO for better detection
* Improve dataset size
* Deploy as app

---
