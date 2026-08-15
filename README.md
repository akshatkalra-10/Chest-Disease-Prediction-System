# 🫁 Chest X-Ray AI — Deep Learning Pulmonary Disease Classifier

An AI-powered web application that classifies chest X-ray images into **4 disease categories** using Convolutional Neural Networks (ResNet50 Transfer Learning) and OpenCV CLAHE contrast normalization.

---

## 🎯 Features

- ⚡ **Instant Multi-Class Disease Prediction** (COVID-19, Normal, Pneumonia, Tuberculosis)
- 📊 **Class Confidence Vectors & Risk Badges**
- 🔬 **CLAHE Image Enhancement Pipeline** for standardized X-ray contrast
- 🎨 **Cozy Light-Mode Web Interface** (Responsive, Drag & Drop Upload, Preview Grid)
- 🔌 **Flask REST API Backend** for model serving

---

## 🗂️ Project Structure

```
chest-xray-ai/
├── backend/
│   ├── app.py                # Flask REST API server
│   ├── model.py              # TensorFlow inference engine & CLAHE preprocessing
│   └── requirements.txt      # Python dependencies
├── frontend/
│   ├── index.html            # Web interface
│   ├── style.css             # Cozy light-mode CSS design system
│   └── script.js             # Client-side upload & prediction logic
├── model_training/
│   └── Chest_Xray_Training.ipynb # 17-Step Google Colab notebook for GPU training
├── models/
│   └── README.md             # Instructions for chest_xray_model.h5
└── README.md
```

---

## 🛠️ Technology Stack

- **Deep Learning Framework:** TensorFlow / Keras (ResNet50 Backbone)
- **Computer Vision:** OpenCV (CLAHE), Pillow
- **Backend API:** Python, Flask, Flask-CORS
- **Frontend UI:** HTML5, CSS3 (Vanilla), JavaScript

---

## 🚀 Quick Start Guide

### 1. Install Backend Dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 2. Download / Place Trained Model
Place `chest_xray_model.h5` inside the `models/` directory:
```
models/chest_xray_model.h5
```

### 3. Start the Web Server
```bash
cd backend
python app.py
```

Open **`http://localhost:5000`** in your browser!

---

## 📊 Dataset

The dataset used for training this model can be found on Kaggle:
[Chest X-Ray (Pneumonia, Covid-19, Tuberculosis)](https://www.kaggle.com/datasets/jtiptj/chest-xray-pneumoniacovid19tuberculosis?utm_source=chatgpt.com)

---

## 📓 Model Training

To train or fine-tune the model on Google Colab with GPU acceleration, use the provided notebook:
[`model_training/Chest_Xray_Training.ipynb`](model_training/Chest_Xray_Training.ipynb)

---

## 📄 License

MIT License — Created by [akshatkalra-10](https://github.com/akshatkalra-10).
# Chest-Disease-Prediction-System

