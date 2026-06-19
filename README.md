# 🏡 California Housing Price Prediction

An end-to-end machine learning pipeline that predicts **median house values** across California districts using the classic California Housing dataset.

---

## 📁 Project Structure

```
california-housing/
│
├── data/
│   └── housing.csv                  # Raw dataset (not tracked — see Data section)
│
├── notebooks/
│   └── California_Housing_-_Final_Analysis.ipynb   # Full EDA + modeling notebook
│
├── src/
│   └── train.py                     # Standalone training script
│
├── models/
│   └── best_model.pkl               # Saved stacking ensemble (generated after training)
│
├── README.md
└── requirements.txt
```

---

## 📊 Dataset

**Source:** [California Housing Dataset](https://www.kaggle.com/datasets/camnugent/california-housing-prices)

The dataset contains one row per California census district and includes:

| Feature | Description |
|---|---|
| `longitude` / `latitude` | Geographic coordinates |
| `housing_median_age` | Median age of district housing units |
| `total_rooms` | Total rooms across all households |
| `total_bedrooms` | Total bedrooms across all households |
| `population` | District population |
| `households` | Number of households |
| `median_income` | Median income (in tens of thousands of USD) |
| `ocean_proximity` | Categorical proximity to the ocean |
| `median_house_value` | **Target** — median house value (USD) |

> Download `housing.csv` from Kaggle and place it in the `data/` folder before running anything.

---

## 🔬 Methodology

### 1. Data Cleaning
- Dropped rows with missing values (`total_bedrooms` had ~200 NaN entries)
- 80/20 train-test split with `random_state=42`

### 2. Exploratory Data Analysis
- Correlation heatmap to identify feature relationships
- Skewness analysis across all numeric features
- Geographic scatter plot (latitude/longitude vs. house value)

### 3. Feature Engineering
- **Log transformations** applied to right-skewed features: `population`, `total_rooms`, `households`, `total_bedrooms`, `median_income`
- **One-hot encoding** of `ocean_proximity`
- **New ratio features:**
  - `bedroom_ratio = total_bedrooms / total_rooms`
  - `household_rooms = total_rooms / households`
- Same transformations applied identically to the test set

### 4. Model Training & Tuning

| Model | Tuning Method |
|---|---|
| **Random Forest** | `RandomizedSearchCV` (n_estimators, max_depth, min_samples_split) |
| **LightGBM** | `RandomizedSearchCV` (n_estimators, learning_rate, num_leaves, max_depth, subsample, colsample_bytree) |
| **Stacking Ensemble** | RF + LightGBM as base learners → Ridge meta-learner (α=1.0), 3-fold CV |

- PyCaret was also used for rapid baseline comparison across multiple regression algorithms

### 5. Evaluation & Explainability
- Metrics: **RMSE** and **R² Score**
- **Permutation Importance** used to rank features by their contribution to the stacked model's predictions

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/Bonelesscow1/california-housing.git
cd california-housing
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add the dataset
Download `housing.csv` from Kaggle and place it at:
```
data/housing.csv
```

### 4a. Run the notebook
```bash
jupyter notebook notebooks/California_Housing_-_Final_Analysis.ipynb
```

### 4b. Or run the training script directly
```bash
python src/train.py
```
The trained stacking model will be saved to `models/best_model.pkl`.

---

## 📦 Requirements

See [`requirements.txt`](requirements.txt) for the full list. Core dependencies:

- `scikit-learn` — preprocessing, modeling, evaluation
- `lightgbm` — gradient boosting regressor
- `pycaret` — automated model comparison
- `pandas` / `numpy` — data manipulation
- `matplotlib` / `seaborn` — visualization

---

## 📈 Results

| Model | RMSE | R² |
|---|---|---|
| Random Forest (baseline) | — | 0.8194129973704567 |
| Random Forest (tuned) | - | 0.8213427323827049 |
| LightGBM (tuned) | 45678.2051 | 0.8474 |
| **Stacking Ensemble** | **45613.9228** | **0.8479** |



---

## 📌 Notes

- All feature engineering steps are applied **separately** to train and test sets to prevent data leakage
- PyCaret setup uses the pre-engineered `train_data` (not raw data)
- Permutation importance is computed on the final stacking model against the held-out test set
