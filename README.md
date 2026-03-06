# 🧬 Breast Cancer Detection using Machine Learning

## 📌 Overview

This project builds a machine learning model to predict whether a breast tumor is **benign (non-cancerous)** or **malignant (cancerous)** using tumor cell features.

The model is trained on the **Breast Cancer Wisconsin Diagnostic Dataset** and deployed as an interactive **Streamlit web application** that allows users to input tumor characteristics and receive a prediction.

This project demonstrates a complete machine learning workflow including data analysis, model training, evaluation, comparison, and deployment.

---

## 📊 Dataset

The dataset used in this project is the **Breast Cancer Wisconsin Diagnostic Dataset**, which contains features computed from digitized images of breast tumor biopsies.

Key characteristics:

* **569 samples**
* **30 tumor features**
* Target variable:

  * `0` → Malignant
  * `1` → Benign

For deployment, the model was trained using **10 important tumor features**:

* radius_mean
* texture_mean
* perimeter_mean
* area_mean
* smoothness_mean
* concavity_mean
* concave_points_mean
* symmetry_mean
* radius_worst
* area_worst

These features describe tumor **size, shape, and boundary irregularity**, which are important indicators of cancer.

---

## ⚙️ Machine Learning Pipeline

The project follows a structured ML workflow:

### 1️⃣ Data Loading

Dataset loaded using Scikit-learn.

### 2️⃣ Exploratory Data Analysis (EDA)

* Feature distributions
* Correlation analysis
* Class balance visualization

### 3️⃣ Feature Scaling

Features were standardized using **StandardScaler**.

### 4️⃣ Model Training

Two classification models were trained:

* **Logistic Regression**
* **Support Vector Machine (SVM)**

### 5️⃣ Model Evaluation

Models were evaluated using:

* Confusion Matrix
* Accuracy
* Precision
* Recall
* F1 Score
* ROC Curve
* AUC Score

### 6️⃣ Cross Validation

5-fold cross-validation was used to obtain a more reliable estimate of model performance.

### 7️⃣ Model Comparison

| Model               | Accuracy   | Precision  | Recall     | F1 Score   |
| ------------------- | ---------- | ---------- | ---------- | ---------- |
| Logistic Regression | 0.9649     | 0.9589     | 0.9859     | 0.9722     |
| SVM                 | **0.9737** | **0.9722** | **0.9859** | **0.9790** |

The **SVM model** performed slightly better overall and was selected as the final model for deployment.

---

## 🌐 Web Application

A web application was built using **Streamlit** to make the model interactive.

Users can:

* Enter tumor characteristics
* Submit values
* Get prediction:

  * **Benign**
  * **Malignant**

The interface allows quick testing of different tumor characteristics.

---

## 🗂 Project Structure

```
breast-cancer-detection
│
├── model
│   ├── cancer_model.pkl
│   └── scaler.pkl
│
├── notebook
│   └── cancer_detection.ipynb
│
├── app.py
├── requirements.txt
└── README.md
```

---

## 🚀 Running the Project

### 1️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Run the Streamlit app

```bash
streamlit run app.py
```

---

## 🧠 Key Learnings

This project demonstrates:

* Medical data classification
* Feature scaling and preprocessing
* Logistic Regression and SVM models
* Model evaluation metrics
* Cross-validation
* Feature importance analysis
* ML model deployment using Streamlit

---

## ⚠️ Disclaimer

This project is intended for **educational purposes only** and should not be used for real medical diagnosis.

---

## 👨‍💻 Author

**Aniket Sharma**

B.Tech CSE (AI & ML)
Chitkara University
"# Breast_Cancer_Detect" 
