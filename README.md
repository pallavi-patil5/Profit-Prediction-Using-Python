# 🚀 Startup Profit Prediction

A machine learning project that predicts startup profit based on R&D, Administration, and Marketing spend. Compares multiple regression models using GridSearchCV hyperparameter tuning + 5-fold cross-validation and deploys the best model via an interactive Streamlit dashboard.

---

## 📁 Project Structure

```
Profit Prediction/
├── data/
│   └── 50_Startups.csv
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   └── model_info.json
├── notebooks/
│   └── eda.ipynb
├── src/
│   ├── preprocess.py
│   ├── train.py
│   └── evaluate.py
├── app.py
└── requirements.txt
```

---

## 📊 Dataset

- **Source:** 50 Startups dataset
- **Features:** R&D Spend, Administration, Marketing Spend
- **Target:** Profit
- **Size:** 50 rows

---

## 🔍 EDA Insights

- **R&D Spend** has a near-perfect correlation (0.97) with Profit — dominant predictor
- **Administration** has weak correlation (0.20) with Profit — poor predictor
- **Marketing Spend** has moderate correlation with Profit
- Distributions are right-skewed with some extreme values → IQR outlier removal applied
- Scatter plots show slight non-linearity → Polynomial features applied to linear models only

---

## ⚙️ ML Pipeline

1. **Preprocessing** — Missing value imputation (median), IQR outlier removal
2. **Scaling** — StandardScaler applied to all features
3. **Feature Engineering** — Polynomial features (degree tuned via GridSearchCV) applied **only** to Linear Regression and Ridge via sklearn Pipeline. RF and SVR handle non-linearity natively — no poly needed
4. **Hyperparameter Tuning** — GridSearchCV with 5-fold CV for all 4 models
5. **Overfitting Check** — Train RMSE vs CV-RMSE gap printed per model to detect overfitting
6. **Evaluation** — RMSE, MAE, R²
7. **Deployment** — Best model (lowest CV-RMSE) served via Streamlit

---

## 🔧 Hyperparameter Search Spaces

| Model             | Parameters Tuned                                          |
|-------------------|-----------------------------------------------------------|
| Linear Regression | poly degree: [1, 2, 3]                                    |
| Ridge             | poly degree: [1, 2, 3], alpha: [0.01, 0.1, 1, 10, 100]   |
| Random Forest     | n_estimators: [100, 200, 300], max_depth: [None, 3, 5, 10], min_samples_leaf: [1, 2, 4] |
| SVR               | kernel: [rbf, linear], C: [0.1, 1, 10, 100], epsilon: [0.01, 0.1, 1] |

---

## 🏆 Model Comparison

| Model             | RMSE | MAE | R² | Train RMSE | CV-RMSE | Overfit Gap |
|-------------------|------|-----|----|------------|---------|-------------|
| Linear Regression | —    | —   | —  | —          | —       | —           |
| Ridge             | —    | —   | —  | —          | —       | —           |
| Random Forest     | —    | —   | —  | —          | —       | —           |
| SVR               | —    | —   | —  | —          | —       | —           |

> Run `python src/train.py` to populate this table with actual values.

**Selection criteria:** Lowest CV-RMSE (most reliable on 50 rows).
**Overfit Gap** = CV-RMSE − Train-RMSE. A large positive gap means the model memorized training data and generalizes poorly — common with Random Forest on small datasets.

---

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train + tune models (from project root)
python src/train.py

# 3. Launch dashboard
streamlit run app.py
```

---

## 📈 Dashboard Features

- Real-time profit prediction via sliders (updates on every slider change)
- Investment split donut chart
- Spend breakdown bar chart
- Profit trend lines vs each spend category
- Business insights (R&D vs Marketing dominance, admin cost warning, R&D budget signal)

---

## 🛠️ Tech Stack

- **Python 3.13**
- **scikit-learn 1.6.1** — modeling, Pipeline, GridSearchCV, preprocessing, evaluation
- **Streamlit 1.44.1** — interactive dashboard
- **pandas 2.2.3 / numpy 2.2.3** — data manipulation
- **matplotlib 3.10.8** — visualization
- **joblib 1.4.2** — model serialization
