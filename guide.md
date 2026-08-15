# 🫁 Comprehensive Project & Presentation Guide for Teachers
## Chest X-Ray AI — Deep Learning Pulmonary Disease Classification System

> **Student Presentation Handbook:** Use this document to explain every technical decision, mathematical formula, code architecture, dataset choice, and model selection during your project viva or teacher evaluation.

---

## 📌 Executive Summary

**Project Name:** Chest X-Ray AI (PneumoScan)  
**Primary Goal:** To build an automated end-to-end deep learning system that analyzes digital chest X-ray radiographs and classifies them into **4 disease categories**:
1. **COVID-19** (SARS-CoV-2 viral lung infection)
2. **NORMAL** (Healthy lungs)
3. **PNEUMONIA** (Bacterial or viral lung infection)
4. **TUBERCULOSIS** (Mycobacterium tuberculosis infection)

**System Architecture:** Full-stack deep learning application featuring a **ResNet50 Transfer Learning engine**, an **OpenCV CLAHE image preprocessing pipeline**, a **Flask REST API backend**, and a **custom web frontend**.

---

## 📊 Section 1: Dataset Used & Why

### 1.1 Dataset Specifications
- **Total Images:** 7,135 chest X-ray radiographs (JPEG/PNG format)
- **Number of Classes:** 4 distinct classes (`COVID19`, `NORMAL`, `PNEUMONIA`, `TUBERCULOSIS`)
- **Dataset Split:**
  - **Training Set (80%):** 6,326 images
  - **Validation Set:** 38 images
  - **Test Set (20%):** 771 images

### 1.2 Why This Dataset Was Chosen
1. **Multi-Class Pathological Coverage:** Unlike standard binary datasets (which only classify Normal vs. Pneumonia), this dataset includes **COVID-19** and **Tuberculosis**, making it clinically relevant for multi-disease triage.
2. **Balanced Distribution:** Provides adequate representation across classes to prevent model bias towards a single dominant pathology.
3. **Real-World Imaging Diversity:** Images originate from multiple hospitals and scanner models, providing realistic noise, contrast variations, and patient positioning.

---

## 🔬 Section 2: Image Preprocessing — CLAHE Algorithm & Why

### 2.1 The Challenge: X-Ray Exposure & Equipment Variations
Radiographs taken across different hospitals vary significantly in brightness, exposure, and contrast due to differences in X-ray tube voltage (kVp) and detector hardware. Feeding raw uncalibrated images into a neural network reduces diagnostic accuracy.

### 2.2 Algorithm Used: CLAHE (Contrast-Limited Adaptive Histogram Equalization)
Before passing an X-ray to the neural network, the system executes CLAHE via OpenCV:

```python
# Convert RGB to LAB color space
lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
l, a, b = cv2.split(lab)

# Apply CLAHE to Lightness channel (clipLimit = 2.0, tileGridSize = 8x8)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
l = clahe.apply(l)

# Merge back and convert to RGB
lab = cv2.merge([l, a, b])
img_array = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
```

### 2.3 Why CLAHE?
- **Global Histogram Equalization vs. CLAHE:** Traditional histogram equalization over-amplifies noise in flat areas. CLAHE operates on small $8 \times 8$ local contextual regions (*tiles*).
- **Contrast Limiting:** The `clipLimit=2.0` parameter clips histogram spikes, preventing noise amplification while enhancing subtle lung infiltrates, ground-glass opacities, and tuberculous cavities.

---

## 🧠 Section 3: Model Architecture Used & Why

### 3.1 Architecture Selected: ResNet50 (Residual Network)
The system uses **ResNet50** pre-trained on ImageNet as a transfer learning feature extractor.

```
Input Image (224x224x3)
      │
┌─────▼──────────────────────────────┐
│  ResNet50 Convolutional Backbone   │ ──► Extracts 2,048 deep feature vectors
└─────┬──────────────────────────────┘
      │
┌─────▼──────────────────────────────┐
│  GlobalAveragePooling2D            │ ──► Reduces spatial dimensions (7x7 -> 1)
└─────┬──────────────────────────────┘
      │
┌─────▼──────────────────────────────┐
│  BatchNormalization                │ ──► Stabilizes activations
└─────┬──────────────────────────────┘
      │
┌─────▼──────────────────────────────┐
│  Dense(256, activation='relu')     │ ──► Learns non-linear disease representations
└─────┬──────────────────────────────┘
      │
┌─────▼──────────────────────────────┐
│  Dropout(0.5)                      │ ──► Prevents overfitting (deactivates 50% nodes)
└─────┬──────────────────────────────┘
      │
┌─────▼──────────────────────────────┐
│  Dense(4, activation='softmax')    │ ──► Outputs 4 normalized class probabilities
└────────────────────────────────────┘
```

### 3.2 Why ResNet50?
1. **Solves Vanishing Gradient Problem:** Standard deep networks suffer from vanishing gradients during backpropagation. ResNet introduces **Residual Shortcut Connections**:
   $$y = F(x, \{W_i\}) + x$$
   This allows gradients to flow directly through skip connections without attenuation.
2. **Transfer Learning Efficiency:** Training a 50-layer CNN from scratch requires millions of images. Initializing with ImageNet weights allows the network to reuse low-level visual features (edges, textures, shapes) and focus training on high-level pulmonary lesion patterns.
3. **Global Average Pooling:** Replaces memory-heavy Flatten layers, reducing parameter count while preserving spatial invariance.

---

## ⚙️ Section 4: Algorithms & Training Pipeline & Why

### 4.1 Optimization Algorithm: Adam Optimizer
- **Formula:**
  $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$
  $$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
  $$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$
- **Learning Rate:** $\eta = 1 \times 10^{-4}$ (Initial) and $\eta = 1 \times 10^{-5}$ (Fine-tuning)
- **Why Adam?** Combines AdaGrad (adaptive per-parameter learning rates) and RMSProp (moving average of squared gradients). It handles sparse gradients smoothly and converges faster than standard Stochastic Gradient Descent (SGD).

### 4.2 Loss Function: Categorical Cross-Entropy
- **Formula:**
  $$\mathcal{L}_{CE} = -\sum_{i=1}^{N} y_i \log(\hat{y}_i)$$
  Where $y_i$ is the one-hot encoded true label and $\hat{y}_i$ is the Softmax predicted probability.
- **Why Categorical Cross-Entropy?** Measures the divergence between the predicted probability distribution and true class labels for multi-class classification.

### 4.3 Data Augmentation & Why
```python
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)
```
- **Why?** Prevents overfitting by ensuring the neural network learns rotation-invariant and position-invariant pulmonary disease patterns rather than memorizing exact pixel alignments.

### 4.4 Training Callbacks Pipeline
1. `ModelCheckpoint`: Auto-saves the model weights with the highest validation accuracy (`val_accuracy`) to Google Drive.
2. `EarlyStopping`: Monitors `val_loss` and stops training if validation loss fails to improve for 5 consecutive epochs (prevents over-training).
3. `ReduceLROnPlateau`: Halves the learning rate (`factor=0.5`) when validation loss plateaus for 2 consecutive epochs.

---

## 💻 Section 5: Code Architecture & Module Breakdown

### 5.1 Backend Pipeline (`backend/`)
- **[`backend/app.py`](file:///c:/Users/ANSH%20SINGH/Desktop/chest%20xray/backend/app.py):**
  - Built using **Flask** and **Flask-CORS**.
  - Configures 16MB max upload file limit.
  - Exposes REST API endpoints:
    - `POST /api/predict`: Accepts uploaded file(s), calls predictor, returns JSON response with class label, confidence percentage, probability array, and clinical interpretation.
    - `GET /api/health`: Returns server status and model loading state.
- **[`backend/model.py`](file:///c:/Users/ANSH%20SINGH/Desktop/chest%20xray/backend/model.py):**
  - `ChestXrayPredictor` class loads the `.h5` model once into RAM.
  - Dynamically inspects `model.output_shape[-1]` to configure 4-class or 6-class labels.
  - Executes PIL Image loading, CLAHE preprocessing, array reshaping, scaling (`/255.0`), and `model.predict()` batch execution.

### 5.2 Frontend Pipeline (`frontend/`)
- **[`frontend/index.html`](file:///c:/Users/ANSH%20SINGH/Desktop/chest%20xray/frontend/index.html):** Clean HTML5 structure featuring drag & drop upload box, selected file preview grid, and diagnostic result container.
- **[`frontend/style.css`](file:///c:/Users/ANSH%20SINGH/Desktop/chest%20xray/frontend/style.css):** Cozy light theme design system (`#F8FAF9` background, `#FFFFFF` cards, `#0284C7` primary gradient accents, soft rounded corners).
- **[`frontend/script.js`](file:///c:/Users/ANSH%20SINGH/Desktop/chest%20xray/frontend/script.js):**
  - Listens to drag-and-drop events and file selection.
  - Builds HTML5 `FormData` object and posts to `/api/predict`.
  - Dynamically renders interactive result cards with probability progress bars and risk level chips (`risk-low`, `risk-medium`, `risk-high`).

### 5.3 Training Notebook (`model_training/Chest_Xray_Training.ipynb`)
- 17-step Google Colab notebook covering Google Drive mounting, automated ZIP extraction, exploratory dataset statistics, data generators, ResNet50 model construction, GPU training loop, confusion matrix generation, and `.h5` model exporting.

---

## 🎯 Section 6: Expected Teacher Questions & Exact Answers (Viva Preparation)

#### Q1: Why did you use Transfer Learning instead of training a CNN from scratch?
> **Answer:** Training a deep 50-layer CNN from scratch requires hundreds of thousands of medical images and days of compute time. By using ResNet50 pre-trained on ImageNet, the network already understands low-level visual features like edges, curves, and textures. We only need to train the final classification head to recognize high-level medical patterns, achieving higher accuracy in much less time.

#### Q2: What is CLAHE and why did you apply it before prediction?
> **Answer:** CLAHE stands for Contrast-Limited Adaptive Histogram Equalization. X-ray scans from different clinics vary greatly in exposure and contrast. CLAHE computes histogram equalization over small $8 \times 8$ local tiles and clips contrast spikes (`clipLimit=2.0`). This standardizes image lighting across different X-ray machines without amplifying background noise.

#### Q3: What is the purpose of Softmax activation in your output layer?
> **Answer:** Softmax converts unnormalized raw model output scores (logits) into a normalized probability distribution where each value is between 0 and 1, and the sum of all class probabilities equals exactly 1.0 ($100\%$).

#### Q4: How do you prevent overfitting during training?
> **Answer:** We used three key techniques:
> 1. **Data Augmentation:** Random rotations ($15^\circ$), zooming ($10\%$), and horizontal flips.
> 2. **Dropout Layer (`Dropout(0.5)`):** Randomly deactivates 50% of neurons during training to prevent node co-dependency.
> 3. **Early Stopping Callback:** Automatically halts training if validation loss stops decreasing for 5 consecutive epochs.

#### Q5: How does the web frontend connect to the trained model?
> **Answer:** The frontend sends an HTTP `POST` request with the X-ray image file to the Flask REST API at `/api/predict`. The Flask backend uses OpenCV and TensorFlow to preprocess the image, pass it through `chest_xray_model.h5`, and return a JSON object containing the predicted class, confidence percentage, class probabilities, and diagnostic interpretation. The frontend then dynamically renders this data using JavaScript.
