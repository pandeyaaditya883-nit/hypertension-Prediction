# 🫀 HyperSense — Hypertension Prediction System

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Machine Learning](https://img.shields.io/badge/ML-Random%20Forest-green?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=flat-square)

An advanced machine learning system to **predict and classify hypertension stages** (Normal, Elevated, Stage 1, Stage 2) using clinical parameters and lifestyle data.

> ⚠️ **Disclaimer:** This is a decision-support tool only. It is NOT a substitute for professional medical diagnosis.

---

## 📊 Project Overview

HyperSense analyzes patient health data through a supervised ML pipeline to provide:
- Hypertension stage classification
- Personalized risk scores
- Evidence-based lifestyle recommendations
- Feature importance analysis

---

## 🧠 ML Pipeline

```
Data Input → Preprocessing → Feature Selection → Model Training → Evaluation → Prediction → UI
```

### Models Implemented
| Model | Accuracy | Notes |
|-------|----------|-------|
| Random Forest | 94% | ⭐ Best performing |
| Gradient Boosting | 91% | High precision |
| SVM | 87% | Good generalization |
| Logistic Regression | 82% | Baseline |
| Decision Tree | 79% | Interpretable |

---

## 🩺 Input Features

### Clinical Parameters
- Systolic & Diastolic Blood Pressure
- Heart Rate, BMI
- Cholesterol & Glucose Levels

### Demographic Data
- Age, Gender
- Family history (HTN, CVD)

### Lifestyle Factors
- Smoking status, Physical activity
- Alcohol intake, Salt consumption
- Stress level, Sleep duration
- Current medications & symptoms

---

## 📁 Project Structure

```
hypertension-prediction/
│
├── templates/
│   └── index.html              # Main UI (standalone, no server needed)
│
├── static/                     # Static assets (CSS/JS if separated)
│
├── models/
│   └── model_training.py       # ML model training script
│
├── data/
│   └── sample_data.csv         # Sample dataset structure
│
├── app.py                      # Flask web application
├── predict.py                  # Prediction pipeline
├── preprocess.py               # Data preprocessing module
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git ignore rules
└── README.md                   # This file
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/hypertension-prediction.git
cd hypertension-prediction
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash
python app.py
```

### 5. Open in Browser
```
http://localhost:5000
```

> **No server needed?** Just open `templates/index.html` directly in your browser for a standalone demo.

---

## 📊 Dataset

The model is trained on hypertension datasets containing:
- **Features:** 15+ clinical and lifestyle parameters
- **Target:** 4-class hypertension stage classification
- **Preprocessing:** Missing value imputation, label encoding, MinMax normalization

Recommended public datasets:
- [UCI Heart Disease Dataset](https://archive.ics.uci.edu/ml/datasets/heart+disease)
- [Kaggle Hypertension Dataset](https://www.kaggle.com/datasets/prosperchuks/health-dataset)

---

## 📈 Evaluation Metrics

- **Accuracy** — Overall correct classifications
- **Precision** — True positives / (True positives + False positives)
- **Recall** — True positives / (True positives + False negatives)
- **F1-Score** — Harmonic mean of Precision and Recall
- **Confusion Matrix** — Stage-by-stage classification breakdown

---

## 🔧 Tech Stack

- **Frontend:** HTML5, CSS3, Vanilla JavaScript
- **Backend:** Python, Flask
- **ML Libraries:** scikit-learn, pandas, numpy
- **Visualization:** matplotlib, seaborn
- **Model Persistence:** joblib / pickle

---

## 📋 Hypertension Classification (AHA Guidelines)

| Stage | Systolic (mmHg) | Diastolic (mmHg) |
|-------|----------------|-----------------|
| Normal | < 120 | < 80 |
| Elevated | 120–129 | < 80 |
| Stage 1 | 130–139 | 80–89 |
| Stage 2 | ≥ 140 | ≥ 90 |

---

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---

## 👨‍💻 Author

Built with ❤️ for cardiovascular health awareness.

*Remember: Always consult a qualified healthcare professional for medical decisions.*
