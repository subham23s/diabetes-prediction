# =============================================================
# 🩺 DIABETES PREDICTION USING SVM
# =============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub
import os

from sklearn.model_selection import (train_test_split,
                                     cross_val_score,
                                     GridSearchCV)
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score,
                              classification_report,
                              confusion_matrix)
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

print("✅ Libraries imported!")

# =============================================================
# STEP 1 — LOAD DATA USING KAGGLEHUB
# =============================================================
print("\n📥 Downloading dataset...")
path = kagglehub.dataset_download("uciml/pima-indians-diabetes-database")
print(f"Dataset path: {path}")
df = pd.read_csv(os.path.join(path, "diabetes.csv"))

print("\n📊 Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nTarget distribution:")
print(df['Outcome'].value_counts())
print(f"\nDiabetes rate: {df['Outcome'].mean()*100:.1f}%")

# =============================================================
# STEP 2 — EDA VISUALIZATIONS
# =============================================================
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()
features = ['Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction',
            'Age', 'Pregnancies']

for i, feature in enumerate(features):
    df[df['Outcome']==1][feature].hist(ax=axes[i], alpha=0.7,
                                        label='Diabetic',
                                        color='coral', bins=20)
    df[df['Outcome']==0][feature].hist(ax=axes[i], alpha=0.7,
                                        label='Not Diabetic',
                                        color='steelblue', bins=20)
    axes[i].set_title(feature)
    axes[i].legend(fontsize=8)

plt.suptitle('Feature Distributions — Diabetic vs Not Diabetic', fontsize=14)
plt.tight_layout()
plt.savefig('eda_distributions.png')
plt.show()
print("\n✅ EDA plot saved!")

# =============================================================
# STEP 3 — HANDLE ZERO VALUES
# =============================================================
print("\n🔧 Handling invalid zero values...")
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

for col in zero_cols:
    zeros = (df[col] == 0).sum()
    if zeros > 0:
        median_val = df[df[col] != 0][col].median()
        df[col] = df[col].replace(0, median_val)
        print(f"   {col}: replaced {zeros} zeros with median {median_val:.1f}")
print("✅ Zero values handled!")

# =============================================================
# STEP 4 — PREPARE DATA
# =============================================================
X = df.drop('Outcome', axis=1)
y = df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
print("✅ Features scaled!")

# =============================================================
# STEP 5 — CROSS VALIDATION
# =============================================================
print("\n📊 Cross Validation Results (5-fold):")
models = {
    'SVM (RBF kernel)' : SVC(kernel='rbf', random_state=42),
    'SVM (Linear)'     : SVC(kernel='linear', random_state=42),
    'Logistic Reg'     : LogisticRegression(max_iter=1000)
}

cv_results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
    cv_results[name] = scores
    print(f"   {name:<25}: {scores.mean()*100:.2f}% (± {scores.std()*100:.2f}%)")

best_model_name = max(cv_results, key=lambda x: cv_results[x].mean())
print(f"\n✅ Best model: {best_model_name}")

# =============================================================
# STEP 6 — GRIDSEARCHCV
# =============================================================
print("\n🔍 Running GridSearchCV...")
print("   (9 combinations × 5 folds = 45 model fits)")

param_grid = {
    'C'     : [0.1, 1, 10],
    'gamma' : [0.01, 0.1, 1],
    'kernel': ['rbf']
}

grid_search = GridSearchCV(SVC(random_state=42), param_grid,
                           cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train_scaled, y_train)

print(f"\n✅ Best parameters: {grid_search.best_params_}")
print(f"   Best CV Score  : {grid_search.best_score_*100:.2f}%")

# =============================================================
# STEP 7 — TRAIN FINAL MODEL
# =============================================================
print("\n🏋️ Training final SVM with best parameters...")
best_svm = grid_search.best_estimator_
best_svm.fit(X_train_scaled, y_train)

y_pred   = best_svm.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"✅ Test Accuracy: {accuracy*100:.2f}%")
print("\n📋 Detailed Classification Report:")
print(classification_report(y_test, y_pred,
      target_names=['Not Diabetic', 'Diabetic']))

# =============================================================
# STEP 8 — CONFUSION MATRIX
# =============================================================
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Diabetic', 'Diabetic'],
            yticklabels=['Not Diabetic', 'Diabetic'])
plt.title(f'Confusion Matrix — SVM (Accuracy: {accuracy*100:.2f}%)')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()
print("✅ Confusion matrix saved!")

# =============================================================
# STEP 9 — MODEL COMPARISON
# =============================================================
print("\n📊 Final Model Comparison:")
print(f"{'Model':<30} {'CV Score':<20} {'Test Accuracy'}")
print("-" * 65)
for name, scores in cv_results.items():
    print(f"{name:<30} {scores.mean()*100:.2f}% ± {scores.std()*100:.2f}%")
print(f"\n{'SVM (GridSearchCV tuned)':<30} "
      f"{grid_search.best_score_*100:.2f}% CV   → {accuracy*100:.2f}% test")

# =============================================================
# STEP 10 — PREDICT ON NEW PATIENT
# =============================================================
def predict_diabetes(pregnancies, glucose, blood_pressure,
                     skin_thickness, insulin, bmi,
                     diabetes_pedigree, age):
    patient        = np.array([[pregnancies, glucose, blood_pressure,
                                skin_thickness, insulin, bmi,
                                diabetes_pedigree, age]])
    patient_scaled = scaler.transform(patient)
    prediction     = best_svm.predict(patient_scaled)[0]
    result         = "🔴 DIABETIC" if prediction == 1 else "🟢 NOT DIABETIC"
    print(f"\nPatient: Age={age}, Glucose={glucose}, BMI={bmi}, Pregnancies={pregnancies}")
    print(f"Prediction: {result}")

predict_diabetes(6, 148, 72, 35, 0, 33.6, 0.627, 50)
predict_diabetes(1, 85,  66, 29, 0, 26.6, 0.351, 31)
predict_diabetes(8, 183, 64, 0,  0, 23.3, 0.672, 32)

print("\n🎉 Project Complete!")