# 💳 Real-Time Financial Transaction Fraud Detection System

## 🌟 Project Overview

This project implements an end-to-end Machine Learning solution to address the critical problem of identifying fraudulent credit card transactions. The primary focus was navigating the challenges posed by **extreme class imbalance** inherent in financial data (fraudulent cases are less than 0.18% of the data).

The final deliverable is a robust prediction pipeline, deployed as an interactive **Streamlit web application**, simulating real-time transaction risk scoring.

---

## 🔗 Live Application

The live, interactive dashboard where you can test the model's predictions is hosted on Streamlit Community Cloud:

**[https://kiranpmanu-fraud-detection-system.streamlit.app/]**

---

## ⚙️ Tech Stack & Dependencies

| Category | Tools & Libraries | Purpose |
| :--- | :--- | :--- |
| **Language** | `Python` | Core development language. |
| **Data Handling** | `Pandas`, `NumPy` | Data ingestion, cleaning, and manipulation. |
| **Imbalance Handling** | `imblearn` (SMOTE) | Oversampling the minority (fraud) class for effective model training. |
| **Modeling** | `XGBoost`, `Scikit-learn` | High-performance classification and pipeline construction. |
| **Deployment** | `Streamlit`, `joblib` | Creating the interactive web dashboard and serializing the model. |

---

## 🔬 Methodology & Key Steps

### 1. Data Analysis and Feature Engineering
* **Imbalance:** The dataset featured extreme imbalance (Fraud: $\sim 0.172\%$ of transactions).
* **Handling:** **SMOTE (Synthetic Minority Over-sampling Technique)** was applied *only* to the training set to prevent data leakage and ensure the model learned fraud patterns.
* **Feature Creation:** An interaction feature (`V1_x_V3`) was engineered to capture non-linear relationships between the anonymized principal components, significantly boosting model performance.

### 2. Modeling and Optimization
* **Model Selection:** The **XGBoost Classifier** was chosen for its proven performance in skewed data and high stability.
* **Evaluation Focus:** Performance was measured using **F1-Score** and **Precision-Recall AUC**, as traditional accuracy is misleading in highly imbalanced scenarios.
* **Pipeline:** A `scikit-learn Pipeline` was used to ensure the `StandardScaler` and the XGBoost model are loaded and applied consistently during deployment.

### 3. Deployment Adjustment (Crucial Insight)
* The model's initial default threshold ($\mathbf{0.5}$) was too conservative, favoring **Precision** (low false alarms).
* **Fix:** The prediction decision boundary in `app.py` was manually lowered to **$\mathbf{[Insert Final Threshold Here, e.g., 0.2]}$** to significantly increase **Recall** (ability to catch actual fraud), aligning with the financial requirement to minimize missed fraudulent transactions.

---

## 🎯 Final Performance Metrics

These metrics were achieved on the unseen test data after tuning the XGBoost model:

| Metric | Score |
| :--- | :--- |
| **F1-Score (Fraud Class)** | **[Insert Final F1-Score Here]** |
| **Area Under PR Curve (PR-AUC)** | **[Insert Final PR-AUC Score Here]** |
| **Accuracy** | $\sim 99.\text{XX}\%$ (Note: High due to imbalance) |

---

## 🧪 Testing the Application

To test the model's sensitivity to fraud, input the following high-risk values into the live application:

| Input Field | High-Risk Value | Rationale |
| :--- | :--- | :--- |
| **V1 (PC 1)** | **-10.0** | Large negative value typical of fraudulent clusters. |
| **V2 (PC 2)** | **10.0** | Large positive deviation for this component. |
| **V3 (PC 3)** | **-15.0** | Extremely low value, a strong anomaly indicator. |
| **Transaction Amount** | **15.00** | Small amount suggesting a "card test" attempt. |

---

## 🚀 Future Improvements

1.  **Cost-Sensitive Learning:** Integrate a true business cost function to weigh False Negatives (missed fraud) higher than False Positives.
2.  **Advanced Temporal Features:** Introduce time-based features, such as transaction velocity per cardholder, to enhance behavioral anomaly detection.
3.  **Alternative Methods:** Explore Deep Learning models like Autoencoders for unsupervised anomaly detection.