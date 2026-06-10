# Used Car Price Prediction Using Regression Models

**IDEAS – Institute of Data Engineering, Analytics and Science Foundation**
Summer Internship Program 2026

**Author:** Suprava Das, Associate Software Developer

---

## Overview

This project notebook covers end-to-end machine learning workflows across two tasks:

1. **Used Car Price Prediction** – A supervised regression pipeline that preprocesses real-world used car listing data and trains a Random Forest model to predict vehicle prices.
2. **MNIST Digit Clustering** – An unsupervised learning task using K-Means clustering on the MNIST digits dataset, evaluated with a macro-averaged F1 score.

---

## Dataset

- **File:** `used_cars.csv`
- **Source:** [Google Drive](https://drive.google.com/drive/folders/1gieHICVDBbUKMZiSF4YRQMAJic-w50JM?usp=sharing)

The dataset contains used car listings with attributes such as brand, model, mileage, fuel type, engine, transmission, exterior/interior color, accident history, and price.

---

## Project Structure

The notebook is organized into 13 questions covering data loading, preprocessing, model training, and evaluation.

### Part 1 — Used Car Price Prediction

| Question | Topic |
|---|---|
| Q1 | Import packages and load the dataset |
| Q2 | Shuffle and display the dataset |
| Q3 | Dataset overview and missing value analysis |
| Q4 | Standardize missing/invalid string values |
| Q5 | Feature engineering — compute `car_age` from `model_year` |
| Q6 | Format numeric columns (`milage`, `price`) |
| Q7 | Handle low-frequency categories; drop `clean_title` |
| Q8 | Remove price outliers (99th percentile); apply Label Encoding |
| Q9 | Train-test split (80:20) |
| Q10 | Train Random Forest Regressor; evaluate with R², MSE, MAE |

### Part 2 — MNIST Clustering

| Question | Topic |
|---|---|
| Q11 | Load MNIST digits dataset |
| Q12 | Fit K-Means clustering (10 clusters) |
| Q13 | Map cluster labels to true labels; evaluate macro F1 score |

---

## Dependencies

```
pandas
numpy
scikit-learn
scipy
```

Install all dependencies with:

```bash
pip install pandas numpy scikit-learn scipy
```

---

## How to Run

1. Clone or download this repository.
2. Download `used_cars.csv` from the link above and place it in the same directory as the notebook.
3. Launch Jupyter Notebook or JupyterLab:
   ```bash
   jupyter notebook
   ```
4. Open `15-Used_Car_Price_Prediction_Spring_2026.ipynb` and run all cells sequentially.

---

## Key Steps — Used Car Pipeline

**Data Cleaning**
- Missing and invalid strings (`'–'`, `'nan'`, empty strings) are replaced with `'Unknown'`.
- Mileage is stripped of `' mi.'` and commas, then cast to integer.
- Price is stripped of `$` and commas, then cast to float.

**Feature Engineering**
- `car_age` is derived as `2026 − model_year`; the original `model_year` column is dropped.
- Categories appearing in fewer than 1% of rows in `transmission` and `ext_col` are grouped as `'others'`.
- The `clean_title` column is dropped due to low variance.

**Modeling**
- Outliers above the 99th price percentile are removed.
- All categorical columns are label-encoded.
- A `RandomForestRegressor` (100 estimators, `random_state=42`) is trained on an 80/20 split.
- Performance is reported via **R² Score**, **Mean Squared Error (MSE)**, and **Mean Absolute Error (MAE)**.

---

## Key Steps — MNIST Clustering

- The `load_digits` dataset (1797 samples × 64 features) is loaded from scikit-learn.
- `KMeans` is fitted with 10 clusters (`random_state=42`).
- Each cluster is mapped to the most frequent true digit label using `scipy.stats.mode`.
- Performance is evaluated using **macro-averaged F1 score**.

---

## Notes

- `random_state=42` is used throughout for reproducibility.
- The notebook uses `pd.to_numeric(..., errors='coerce')` to handle any remaining non-numeric values during type conversion.
- Label encoding is applied per-column using `sklearn.preprocessing.LabelEncoder`.
