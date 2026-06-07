# NeuroPredict - Alzheimer's Disease Prediction and Detection from MRI Scans

A deep learning project that classifies Alzheimer's disease stages from brain MRI scans using a hybrid CNN+SVM model and Vision Transformer (ViT), on external test data.


# Overview

Alzheimer's Disease (AD) is a progressive neurodegenerative disorder and the most common cause of dementia worldwide. Early detection is critical, as current treatments can only slow progression rather than reverse damage.

This project proposes a hybrid deep learning + machine learning framework that automatically classifies MRI scans into **four stages** of Alzheimer's:

 Non Demented
 Very Mild Dementia
 Mild Dementia
 Moderate Dementia



# Models
 1. CNN + SVM (Primary Model)
- A lightweight **Convolutional Neural Network** extracts hierarchical spatial features from MRI images
- Features are passed to a **Support Vector Machine** with an RBF kernel for classification
- Class imbalance handled via oversampling and balanced class weights

 2. Vision Transformer (ViT) (Comparative Model)
- Divides MRI images into patches and processes them as sequences
- Uses **multi-head self-attention** to capture global contextual patterns
- Implemented for performance comparison against the CNN+SVM approach


# Results

| Model | Accuracy | Precision | Recall | F1 Score | AUC-ROC |
|---|---|---|---|---|---|
| **CNN + SVM** | **94%** | **94%** | **94%** | **94%** | **99%** |
| Vision Transformer (ViT) | 76% | 74% | 74% | 73% | 92% |


#Dataset

- **Primary:** [OASIS (Open Access Series of Imaging Studies)](https://www.oasis-brains.org/)
- **Split:** 70% Training / 15% Validation / 15% Testing
- **External test set** used separately to evaluate model generalization

| Class | Train | Validation | Test |
|---|---|---|---|
| Non Demented | 8160 | 1440 | 1334 |
| Mild Dementia | 7616 | 1344 | 1014 |
| Very Mild Dementia | 7616 | 1344 | 1127 |
| Moderate Dementia | 5494 | 969 | 1307 |


# Tech Stack

- **Language:** Python
- **Deep Learning:** PyTorch, TensorFlow/Keras
- **ML Classifier:** Scikit-learn (SVM)
- **Image Processing:** OpenCV, NumPy, Pandas
- **Training Environment:** Google Colab (GPU)
- **Frontend:** HTML, CSS, JavaScript
- **IDE:** Visual Studio Code


# Preprocessing Pipeline

1. Grayscale conversion
2. Resize to **224 × 224** pixels
3. CLAHE-based contrast enhancement
4. Intensity normalization
5. Tensor preparation (224 × 224 × 1)


# How to Run

 1. Clone the repository
git clone https://github.com/Priyankashrestha16/Alzheimer-s-disease-prediction-and-detection.git
cd Alzheimer-s-disease-prediction-and-detection

2. Create a virtual environment
python -m venv venv
venv\Scripts\activate

 3. Install dependencies
pip install -r requirements.txt

4. Add your environment variables
Create a .env file and add:
SUPABASE_URL=your_supabase_url
SUPABASE_KEY=your_supabase_key

5. Run the application
python main.py
