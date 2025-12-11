# 🩺 Liver Disease Health Risk Assessment
### Machine Learning–Driven Risk Prediction + Power BI Dashboard

This project builds an **end-to-end liver disease risk assessment system** using Python (Random Forest), clinical biomarkers, and Power BI for interactive visualization.

It includes:

- 🔍 Data preprocessing & feature engineering  
- 🤖 ML-based liver disease risk prediction  
- 📈 Power BI dashboard for clinical insights  
- 🔬 Biomarker analysis & visual exploration  
- 🎯 Patient risk stratification (Low / Medium / High)

---

## 📁 Project Structure
```
LiverDiseasePatientPrediction/
│
├── data/
│ ├── train.csv
│ ├── test.xlsx
│ └── processed_risk_scores.csv ← Output for Power BI
│
├── health_risk_pipeline.py ← ML pipeline script
│
├── dashboard.pbix ← Power BI dashboard
│
└── README.md
```


---

## 🚀 Project Overview

The goal of this project is to help healthcare analysts and clinicians identify **patients at high risk of liver disease** using machine learning and clinical biomarkers.

The system:

1. Processes raw clinical biomarker data  
2. Trains a Random Forest classifier to predict liver disease likelihood  
3. Generates a numeric `risk_score` (0–1) and categorical `risk_category`  
4. Exports the output to Power BI for visualization  
5. Provides insights into biomarkers influencing liver disease risk  

---

## 🔧 Machine Learning Pipeline

### **1. Data Cleaning & Preprocessing**
- Normalized inconsistent column names  
- Encoded gender values (Male/Female)  
- Renamed mismatched train/test columns  
- Removed special characters (`0xa0` non-breaking spaces)  
- Filled missing values using median imputation  

### **2. Model Training**
A **RandomForestClassifier** was trained with:

```python
RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    random_state=42
)
```
### 📈 3. Evaluation Results (Validation Set)

The Random Forest model achieved the following performance on the validation dataset:

| Metric      | Score |
|-------------|-------|
| Accuracy    | **1.00** |
| Precision   | **1.00** |
| Recall      | **0.99 – 1.00** |
| F1 Score    | **1.00** |
| ROC-AUC     | **1.000** |

> 🔍 **Note:** The extremely high scores suggest the dataset is highly separable or contains strong predictive features. This is common in structured clinical datasets such as liver biomarkers.

