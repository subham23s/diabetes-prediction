# 🩺 Diabetes Prediction using SVM

Predicts whether a patient has diabetes using Support Vector Machine (SVM) with RBF kernel. Includes Cross Validation, GridSearchCV hyperparameter tuning and automatic dataset download via kagglehub. Built with Python and scikit-learn.

---

## 📊 Project Overview

This project works on the Pima Indians Diabetes Dataset (768 patients, 8 medical features) and solves a binary classification problem — does the patient have diabetes (1) or not (0)?

Key highlights: invalid zero values are handled medically (Glucose=0 is impossible), three models are compared using 5-fold Cross Validation, and GridSearchCV automatically finds the best SVM parameters.

---

## 🎯 Results

| Model | CV Score |
|-------|---------|
| SVM (RBF kernel) | ~77% |
| SVM (Linear) | ~76% |
| Logistic Regression | ~76% |
| **SVM (GridSearchCV tuned)** | **~78%** ✅ |

---

## 🆕 What's New (vs previous projects)

| Concept | Explanation |
|---------|------------|
| SVM | Finds maximum margin boundary between classes |
| RBF Kernel | Handles non-linear patterns using kernel trick |
| Cross Validation | Tests model on 5 different splits for reliable score |
| GridSearchCV | Automatically finds best C and gamma values |
| kagglehub | Downloads dataset automatically — no manual download |

---

## 🧹 Data Preprocessing

- Replaced medically impossible zeros in Glucose, BMI, BloodPressure, SkinThickness, Insulin with column median
- Applied StandardScaler — critical for SVM distance calculations
- Used stratify=y in train/test split to maintain diabetes ratio

---

## 🧠 Custom Predictions

```
Age=50, Glucose=148, BMI=33.6, Pregnancies=6  → 🔴 DIABETIC
Age=31, Glucose=85,  BMI=26.6, Pregnancies=1  → 🟢 NOT DIABETIC
Age=32, Glucose=183, BMI=23.3, Pregnancies=8  → 🔴 DIABETIC
```

---

## 📁 Project Structure

```
diabetes-prediction/
│
├── diabetes.py               # Main script
├── requirements.txt          # Dependencies
├── eda_distributions.png     # Feature distributions
├── confusion_matrix.png      # Model evaluation
└── .gitignore
```

---

## 🚀 How to Run

**1. Clone the repository**
```bash
git clone https://github.com/subham23s/diabetes-prediction.git
cd diabetes-prediction
```

**2. Create and activate virtual environment**
```bash
python -m venv venv
venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Setup Kaggle API** (one time only)

> Get your API key from [kaggle.com/settings](https://www.kaggle.com/settings) and place `kaggle.json` in `C:\Users\<your-username>\.kaggle\`

**5. Run the project**
```bash
python diabetes.py
```

Dataset downloads automatically via kagglehub — no manual download needed!

---

## 🧠 What I Learned

- How SVM finds the optimal decision boundary using maximum margin
- How the RBF kernel handles non-linear data
- Why Cross Validation gives more reliable accuracy than a single split
- How GridSearchCV automates hyperparameter tuning
- How to handle medically invalid data (zeros in medical features)

---

## 👨‍💻 Author

**Subham Mishra**
BTech 2nd Year | CSE (AI/ML)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://www.linkedin.com/in/subhammishra23/)


---

## 📌 Day 6 of My Daily AI/ML Build Challenge

Check out my other projects on [GitHub](https://github.com/subham23s).