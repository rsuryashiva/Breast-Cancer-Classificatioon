# 🧬 Breast Cancer Diagnosis using Machine Learning

## 📌 Problem Statement

Build a model to classify tumors as:

* Benign 🟢
* Malignant 🔴

Early detection is critical — minimizing **false negatives (missed cancers)** is the priority.

---

## 📊 Dataset

Breast Cancer Wisconsin Dataset

* 569 samples
* 30 numerical features
* Target:

  * B → Benign (0)
  * M → Malignant (1)

---

## 🔍 Exploratory Data Analysis

Key findings:

* No missing values
* Slight class imbalance
* Strong feature separation between classes
* High correlation between features → PCA used
* Outliers correspond to malignant cases (not noise)

---

## ⚙️ ML Pipeline

1. Data Preprocessing
2. Feature Scaling
3. Dimensionality Reduction (PCA)
4. Model Training (SVM)
5. Hyperparameter Tuning (GridSearchCV)
6. Evaluation (Recall-focused)

---

## 🧠 Model Strategy

* Baseline: Logistic Regression
* Final Model: SVM (RBF Kernel + PCA)

### Why?

* Handles high-dimensional data well
* Captures non-linear decision boundaries
* PCA reduces redundancy

---

## 🎯 Optimization

* Cross-validation: StratifiedKFold (k=5)
* Metric: **Recall** (critical for medical diagnosis)

---

## 📈 Results

* High Recall achieved ✅
* Good generalization on test data
* Confusion matrix shows low false negatives

---

## 📂 Project Structure

```
data/
notebooks/
src/
models/
outputs/
main.py
```

---

## 🚀 Run the Project

```bash
git clone https://github.com/yourusername/breast-cancer-diagnosis.git
cd breast-cancer-diagnosis

pip install -r requirements.txt
python main.py
```

---

## 💡 Future Improvements

* Deploy using FastAPI
* Add Streamlit UI
* Feature importance visualization
* Try XGBoost

---

## 👨‍💻 Author

Surya Shiva R
