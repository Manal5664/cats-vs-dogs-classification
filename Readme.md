# 🐱🐶 Cats vs Dogs Classification

This repository contains a Jupyter Notebook (`cats_vs_Dogs_classification.ipynb`) that implements a **Convolutional Neural Network (CNN)** to classify images of cats and dogs.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/14oa2JBVVGyhmm5KvWAXS3AyAr6ulcIG8#scrollTo=wU2tU5DMeTIf)

---

## 📌 Project Overview
- **Dataset**: [Dogs vs Cats (Kaggle)](https://www.kaggle.com/salader/dogsvscats), downloaded via `kagglehub`.
- **Model**: Built with TensorFlow/Keras using:
  - Convolutional Layers (`Conv2D`)
  - **Batch Normalization**
  - **Max Pooling**
  - **Dropout** (to prevent overfitting)
  - Dense layers for classification
- **Image size**: 256×256 RGB
- **Task**: Binary classification → Cat 🐱 or Dog 🐶
---

### 📦 `requirements.txt`
```txt
tensorflow>=2.8
keras>=2.8
opencv-python
matplotlib
scikit-learn
panda
kagglehub
jupyter
```
## 🖼️ Inference Example
```python
import cv2
import matplotlib.pyplot as plt

test_img = cv2.imread('/content/cattt.jpeg')
plt.imshow(test_img)
test_img = cv2.resize(test_img, (256, 256))
test_input = test_img.reshape((1, 256, 256, 3))
model.predict(test_input)
```
---
## 🚀 Notes
- Implemented with **TensorFlow/Keras**.
- Applied **Dropout** and **Batch Normalization** to improve generalization.
- Images resized to **256×256 RGB** before training.
- Dataset is large, so it is not included in this repository (download using `kagglehub` or Kaggle API).
- Model saved as `model.h5` for inference.

---

### 📊 Results
- **Training Accuracy**: ~95%  
- **Validation Accuracy**: ~93%  
- **Loss Curves**: Model converged smoothly with reduced overfitting due to dropout.  

### **Example Accuracy plot during training:**

![Accuracy Plot](accuracy.png) 

### **Example Loss plot during training:**

![Loss Plot](Loss.png)

---

