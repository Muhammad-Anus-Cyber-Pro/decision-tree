# 🫀 Heart Disease Prediction — Machine Learning Project

> Predicting heart disease using Decision Tree Classifier  
> Dataset: UCI Heart Disease | 303 patients | 13 features

---

## 📊 Project Overview

Built an end-to-end Machine Learning pipeline to predict whether a patient 
has heart disease based on clinical measurements. Demonstrated the 
overfitting problem and fixed it using hyperparameter tuning.

**Goal:** Binary Classification — Heart Disease: Yes / No  
**Algorithm:** Decision Tree Classifier (scikit-learn)  
**Dataset:** UCI Heart Disease Dataset (Kaggle)

---

## 🎯 Results

| Model | Training Accuracy | Test Accuracy | Gap |
|---|---|---|---|
| Overfitted (no limit) | ~100% | ~70% | ~30% ❌ |
| Good Model (max_depth=4) | ~86% | ~78% | ~8% ✅ |

**Cross Validation (5-fold): ~79% ± 2%**

---

## 📁 Project Structure
heart-disease-prediction/
│
├── heart_disease_prediction.ipynb  # Main notebook
├── heart_disease_model.pkl         # Saved trained model
├── feature_names.pkl               # Feature names
│
├── images/
│   ├── decision_tree_plot.png      # Tree visualization
│   ├── confusion_matrix.png        # Confusion matrix
│   ├── depth_tuning.png            # Depth tuning graph
│   ├── model_comparison.png        # Model comparison
│   └── eda_analysis.png            # EDA graphs
│
└── README.md

---

## 📈 Visualizations

### Decision Tree
![Decision Tree](images/decision_tree_plot.png)


### Depth Tuning — How max_depth was chosen
![Depth Tuning](images/depth_tuning.png)

### Model Comparison
![Model Comparison](images/model_comparison.png)

### Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

---

## 🧪 Live Prediction Demo

```python
import pickle, pandas as pd

# Load model
with open('heart_disease_model.pkl', 'rb') as f:
    model = pickle.load(f)

# New patient data
patient = pd.DataFrame({
    'age': [63], 'sex': [1], 'cp': [3],
    'trestbps': [145], 'chol': [233], 'fbs': [1],
    'restecg': [0], 'thalach': [150], 'exang': [0],
    'oldpeak': [2.3], 'slope': [0], 'ca': [0], 'thal': [1]
})

pred = model.predict(patient)[0]
prob = model.predict_proba(patient)[0]

print("HEART DISEASE DETECTED" if pred == 1 else "No Disease")
print(f"Confidence: {max(prob):.1%}")
```

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.10-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange)
![Pandas](https://img.shields.io/badge/Pandas-2.0-green)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7-red)

- **Python 3.10**
- **scikit-learn** — DecisionTreeClassifier
- **Pandas** — Data manipulation
- **Matplotlib / Seaborn** — Visualization
- **Pickle** — Model serialization

---

## 🚀 How to Run

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/heart-disease-prediction.git

# 2. Folder
cd heart-disease-prediction

# 3. Libraries install
pip install pandas numpy scikit-learn matplotlib seaborn

# 4. open Jupyter notebook
jupyter notebook heart_disease_prediction.ipynb
```

---

## 📚 What I Learned

- End-to-end ML pipeline banana
- Overfitting vs Underfitting — practically demonstrate kiya
- Hyperparameter tuning — `max_depth`, `min_samples_split`, `min_samples_leaf`
- Model evaluation — Precision, Recall, F1-Score, Confusion Matrix
- Cross Validation — reliable performance estimate
- Model serialization — deployment ke liye ready

---

## 👤 Author

**Muhammad Anus Naseer**  
[LinkedIn](https://www.linkedin.com/in/muhammad-anas-cyberpro/) | 
[GitHub](https://github.com/Muhammad-Anus-Cyber-Pro)