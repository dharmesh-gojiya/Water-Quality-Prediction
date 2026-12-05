# Water Quality Prediction and Analysis Using Machine Learning

# Live Demo

**Try the Water Quality Prediction Application:**

[Open Water Quality Prediction App](https://water-quality-prediction-analysis.streamlit.app/)

- **GitHub Repository (Source Code & Dataset):** [https://github.com/dharmesh-gojiya/Water-Quality-Prediction](https://github.com/dharmesh-gojiya/Water-Quality-Prediction)
- **Live Interactive App (Streamlit Community Cloud):** [https://water-quality-prediction-analysis.streamlit.app/](https://water-quality-prediction-analysis.streamlit.app/)

Visitors can explore the complete Machine Learning notebook and dataset here on GitHub, or click the **Live Demo** link above to open the live Streamlit app and test water quality measurements directly in their browser.

## Project Overview
This project develops a supervised Machine Learning classification system and an interactive Streamlit web application to predict whether a water sample matches **Potable (`1`)** or **Non-potable (`0`)** patterns based on nine physical and chemical water quality measurements.

> **Important Disclaimer:** This application is an educational Machine Learning prediction tool. Its predictions are not a guarantee of drinking-water safety. Always rely on approved laboratory testing and relevant public-health authorities before deciding whether water is safe to drink.

## Problem Statement
Water potability depends on multiple measurable chemical and physical properties working together. Raw spreadsheets do not directly reveal how these values relate to potability, and real-world water datasets contain missing values and class imbalance. The task is to explore and clean `water_potability.csv` without data leakage, train and tune classification models, select the best model fairly using training cross-validation, and deploy it in a beginner-friendly Streamlit app.

## Dataset Description
- **File:** `water_potability.csv`
- **Total Records:** 3,276 samples (0 duplicate rows)
- **Columns:** 10 (9 numerical input features + 1 binary target column `Potability`)
- **Missing Values:** `ph` (491), `Sulfate` (781), `Trihalomethanes` (162) — total 1,434 missing values, handled inside Scikit-learn `Pipeline` objects using `SimpleImputer(strategy="median")` fitted only on training data.
- **Target Class Balance:**
  - `0` (Non-potable): 1,998 samples (60.99%)
  - `1` (Potable): 1,278 samples (39.01%)

## Nine Input Features
1. `ph` — Acidity or alkalinity level of water (0 to 14)
2. `Hardness` — Capacity of water to precipitate soap (mg/L)
3. `Solids` — Total dissolved solids (ppm)
4. `Chloramines` — Amount of chloramines disinfectant (ppm)
5. `Sulfate` — Amount of dissolved sulfates (mg/L)
6. `Conductivity` — Electrical conductivity of water (uS/cm)
7. `Organic_carbon` — Amount of organic carbon (ppm)
8. `Trihalomethanes` — Amount of trihalomethanes (ug/L)
9. `Turbidity` — Measure of cloudiness / light-emitting properties (NTU)

## Machine Learning Algorithms Used
All three required algorithms are implemented inside Scikit-learn `Pipeline` objects (`random_state=42`, 80/20 stratified train/test split) and tuned on training data using `GridSearchCV` with 5-fold `StratifiedKFold` optimizing **F1-score for Class 1 (Potable)**:
1. **Logistic Regression** (`SimpleImputer(strategy="median")` + `StandardScaler` + `LogisticRegression`)
2. **Decision Tree Classifier** (`SimpleImputer(strategy="median")` + `DecisionTreeClassifier`)
3. **Random Forest Classifier** (`SimpleImputer(strategy="median")` + `RandomForestClassifier`)

## Actual Model Performance Results

| Model | Mean Training CV F1 (Class 1) | Test Accuracy | Test Precision (Class 1) | Test Recall (Class 1) | Test F1 (Class 1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 0.0000 | 0.6098 | 0.0000 | 0.0000 | 0.0000 |
| Logistic Regression (Tuned) | 0.4179 | 0.5305 | 0.4217 | 0.5469 | 0.4762 |
| Decision Tree (Baseline) | 0.5015 | 0.5960 | 0.4813 | 0.4531 | 0.4668 |
| Decision Tree (Tuned) | 0.5076 | 0.5960 | 0.4838 | 0.5234 | 0.5028 |
| Random Forest (Baseline) | 0.4535 | 0.6631 | 0.6446 | 0.3047 | 0.4138 |
| **Random Forest (Tuned)** | **0.5497** | **0.6402** | **0.5450** | **0.4727** | **0.5063** |

- **Selected Final Model:** `Random Forest (Tuned)` (`n_estimators=200`, `max_depth=None`, `min_samples_leaf=5`, `class_weight="balanced"`), chosen strictly based on the highest Mean 5-Fold Training CV F1-Score (`0.5497`).

## Project Structure
```text
Water-Quality-Prediction/
├── water_potability.csv
├── water_quality_analysis.ipynb
├── app.py
├── requirements.txt
├── best_water_potability_model.joblib
├── README.md
└── .gitignore
```

## Installation Instructions
```bash
pip install -r requirements.txt
```

## How to Run the Jupyter Notebook
Open the notebook interactively:
```bash
python -m notebook water_quality_analysis.ipynb
```
Or execute it from start to finish via CLI to regenerate `best_water_potability_model.joblib`:
```bash
python -m nbconvert --to notebook --execute --inplace water_quality_analysis.ipynb
```

## How to Launch the Streamlit Application
```bash
streamlit run app.py
```
If `streamlit` is not recognized on your system `PATH`, run:
```bash
python -m streamlit run app.py
```

## Limitations
- Several columns (`ph`, `Sulfate`, `Trihalomethanes`) contain substantial missing values filled via median imputation, which adds uncertainty.
- Class 1 F1-score (~0.51) shows that these nine measurements alone cannot cleanly separate all potable and non-potable samples.
- The dataset does not include microbiological contaminants (bacteria, viruses, parasites), heavy metals (lead, arsenic), or pesticides.

## Laboratory Testing Disclaimer
This application is an educational Machine Learning prediction tool. Its predictions are not a guarantee of drinking-water safety. Always rely on approved laboratory testing and relevant public-health authorities before deciding whether water is safe to drink.
