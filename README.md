# ML-Project

Introduction to Machine Learning semester project. A 5-part pipeline taking a real-world dataset through the complete machine learning lifecycle.

# Telecom Customer Churn Prediction Pipeline

## Project Overview
This repository contains a semester-long machine learning project focused on predicting customer churn in the telecommunications industry. The goal is to identify customers who are highly likely to cancel their service, allowing companies to proactively offer retention incentives. The project approaches this as a binary classification problem (`Churn`: Yes/No).

## Dataset
The project utilizes the **IBM Telco Customer Churn** dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`) sourced from Kaggle.
- **Size:** 7,043 rows
- **Features:** A mix of numeric (e.g., `tenure`, `MonthlyCharges`, `TotalCharges`) and categorical variables (e.g., `Contract`, `PaymentMethod`, `InternetService`).
- **Target Variable:** `Churn` (Binary: Yes/No)

## Technologies Used
- **Language:** Python
- **Data Manipulation:** pandas, NumPy
- **Visualization:** matplotlib, seaborn
- **Classical Machine Learning & Interpretability:** scikit-learn (`Pipeline`, `ColumnTransformer`, `OneHotEncoder`, `StandardScaler`, `PCA`, `KMeans`, `permutation_importance`)
- **Deep Learning:** PyTorch (`nn.Module`, `BatchNorm1d`, `Dropout`, `BCEWithLogitsLoss`, `AdamW`)
- **Model Serialization:** joblib

## Project Architecture & Workflow

### 1. Exploratory Data Analysis & Leakage-Free Preprocessing (Part 1)
- **Data Cleaning:** Handled missing/blank `TotalCharges` entries for zero-tenure subscribers and standardized target encoding (`Churn`: Yes → `1`, No → `0`).
- **Anti-Leakage Pipeline:** Performed a stratified 80/20 train-test split prior to any transformation. Built a `scikit-learn` `ColumnTransformer` applying `StandardScaler` to numerical features (`tenure`, `MonthlyCharges`, `TotalCharges`) and `OneHotEncoder(handle_unknown="ignore")` to categorical variables—fitted strictly on training data.

### 2. Baseline Models & Hyperparameter Tuning (Parts 2–3)
- **Baselines (Part 2):** Trained Logistic Regression, Decision Tree, and Random Forest pipelines and compared them on Accuracy, F1-Score, and ROC-AUC with confusion matrices.
- **Tuning (Part 3):** Tuned Logistic Regression and Random Forest with `GridSearchCV` (5-fold stratified cross-validation, ROC-AUC scoring), including `class_weight="balanced"` to handle class imbalance.
- **Winner:** Tuned Logistic Regression achieved **0.8411 ROC-AUC** and **0.8055 Accuracy** on the held-out test set (Tuned Random Forest: 0.8390 ROC-AUC).
- Serialized the winning pipeline (`churn_model_pipeline.joblib`) for reproducible inference and downstream comparison.

### 3. Deep Learning: Regularized PyTorch MLP (Part 4.1)
- **Architecture:** Multi-Layer Perceptron (`Input -> Linear(128) -> BatchNorm -> ReLU -> Dropout(0.35) -> Linear(64) -> BatchNorm -> ReLU -> Dropout(0.25) -> Linear(1)`).
- **Training & Regularization:** Carved out a stratified validation split from the training set only; trained using `BCEWithLogitsLoss(pos_weight=...)` to address class imbalance, `AdamW` optimizer with $L_2$ weight decay (`1e-2`), and Early Stopping restoring best validation weights.
- **Held-Out Test Performance:** Achieved **0.8386 ROC-AUC** and **0.7914 Recall** on the untouched test set.

### 4. Unsupervised Customer Segmentation (Part 4.2)
- **Dimensionality Reduction & Clustering:** Applied PCA and K-Means clustering (`k = 3`, validated via Silhouette Score across $k \in [2, 6]$) strictly on preprocessed training features without exposing churn labels.
- **Key Segments Identified:**
  - **High-Risk Month-to-Month Segment:** Short tenure (`< 12 months`) and elevated monthly charges (predominantly fiber-optic subscribers without bundled security/support), exhibiting empirical churn well above the ~26.5% baseline.
  - **Mid-Tier / Basic Service Segment:** Moderate tenure with DSL or no-internet plans and lower monthly bills.
  - **Low-Risk Long-Tenure Segment:** Multi-year subscribers locked into one- or two-year contracts with minimal churn.

### 5. Model Comparison, Permutation Importance & Fairness Audit (Parts 4.3–4.4)
- **Model Comparison:** Evaluated the regularized PyTorch MLP side-by-side against the winning Part 3 `scikit-learn` pipeline on the held-out test set. Logistic Regression had higher Accuracy (0.8055 vs. 0.7360) and ROC-AUC (0.8411 vs. 0.8386), while the MLP caught far more churners (Recall 0.7914 vs. 0.5588) with a slightly higher F1 Score (0.6141 vs. 0.6040).
- **Top Churn Drivers (Permutation Importance on F1):**
  - `tenure` (~0.054 mean F1 drop when shuffled)
  - `Contract_Month-to-month` (~0.011 mean F1 drop)
  - `PaymentMethod_Electronic check`, `InternetService_DSL`, and `OnlineSecurity_No`
- **Subgroup Fairness Audit (`SeniorCitizen` & `gender`):**
  - **Gender Parity:** Balanced error rates across `Female` (**Recall = 0.788, FPR = 0.267, FNR = 0.212**) and `Male` (**Recall = 0.796, FPR = 0.299, FNR = 0.204**).
  - **Senior Citizen Disparity:** Higher sensitivity and false-positive rate for `SeniorCitizen=1` (**Recall = 0.908, FPR = 0.492, FNR = 0.092**) compared to `SeniorCitizen=0` (**Recall = 0.750, FPR = 0.256, FNR = 0.250**), reflecting higher baseline churn (~41.7% vs. ~23.6%).
  - **Responsible Deployment:** Predictions are restricted strictly to positive retention interventions (discounts, proactive outreach) rather than punitive actions, paired with ongoing subgroup calibration monitoring.

## Repository Structure
- `ML_Project.ipynb`: End-to-end Jupyter Notebook containing Exploratory Data Analysis (EDA), leakage-free preprocessing, classical ML models, PyTorch MLP, PCA/K-Means clustering, permutation importance, and fairness audit.
- `churn_model_pipeline.joblib`: Serialized winning `scikit-learn` classification pipeline.
- `README.md`: Project documentation and experimental findings.

## How to Run
1. Clone this repository:
   ```bash
   git clone https://github.com/aamat-alt/ML-Project.git
   cd ML-Project
   ```
2. Install the dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn torch joblib
   ```
3. Open `ML_Project.ipynb` in Jupyter or Google Colab and run all cells from top to bottom. Make sure `WA_Fn-UseC_-Telco-Customer-Churn.csv` is in the same folder as the notebook (in Colab, upload it first).
