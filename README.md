# Diabetes Prediction with Machine Learning (Pima Indians Dataset)

Predicting diabetes from routine clinical measurements, with a focus on **handling hidden missing data**, **avoiding data leakage** and **explaining the model** in a way that makes medical sense.

## Overview

Type 2 diabetes often goes undiagnosed for years. A simple model that flags high-risk patients from basic clinical measurements could help decide who needs further testing.

In this project I:

- found that almost half of the dataset had **missing values hidden as zeros**, even though the original documentation says there are none
- built a **leak-free pipeline** (median imputation and scaling are learned only from the training data)
- compared **4 models** (Logistic Regression, Decision Tree, Random Forest, XGBoost) with 5-fold cross-validation
- tuned the **decision threshold** for a screening setting, where missing a diabetic patient is worse than a false alarm
- explained the model with **SHAP** and compared my results with the **original 1988 study**

## Dataset

**Pima Indians Diabetes Database** (Smith et al., 1988): 768 female patients of Pima Indian heritage, aged 21+, from near Phoenix, Arizona.

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | 2-hour plasma glucose in an oral glucose tolerance test (mg/dl) |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skinfold thickness (mm) |
| Insulin | 2-hour serum insulin (mu U/ml) |
| BMI | Body mass index (kg/m²) |
| DiabetesPedigreeFunction | Score based on family history of diabetes |
| Age | Age (years) |
| **Outcome** | **Target: 1 = diabetes, 0 = no diabetes** (34.9% positive) |

## Key finding: hidden missing data

`df.isna()` reports **no missing values**, but a value of 0 is biologically impossible for several measurements. After treating these zeros as missing:

| Feature | Missing | % |
|---|---|---|
| Glucose | 5 | 0.7% |
| BloodPressure | 35 | 4.6% |
| SkinThickness | 227 | 29.6% |
| Insulin | 374 | **48.7%** |
| BMI | 11 | 1.4% |

376 of 768 patients (49%) have at least one missing value. Instead of deleting them, I filled missing values with the **training-set median inside a scikit-learn Pipeline**, so no information from the test set leaks into training. I also added indicator features (`Insulin_measured`, `SkinThickness_measured`) and a WHO-based `BMI_category`.

## Approach

1. **Pre-processing:** invalid zeros → NaN, outlier review (kept clinically plausible extremes, fixed one data-entry error), duplicate and data-type checks
2. **EDA:** feature distributions by outcome, diabetes rate by glucose level, BMI category and age group, correlation analysis
3. **Feature engineering:** missing-value indicators, BMI category
4. **Modelling:** stratified 80/20 split, Pipeline (median imputer → scaler → model), 5-fold stratified cross-validation, class weighting for the imbalanced target
5. **Evaluation:** recall, precision, F1, ROC-AUC, threshold analysis
6. **Explainability:** SHAP values and logistic regression odds ratios

## Results

**Cross-validation on the training set (5-fold):**

| Model | Recall | F1 | ROC-AUC |
|---|---|---|---|
| **Logistic Regression** | 0.752 | **0.694** | **0.846** |
| Random Forest | 0.762 | 0.692 | 0.836 |
| XGBoost | 0.696 | 0.653 | 0.813 |
| Decision Tree (depth 3) | 0.837 | 0.657 | 0.793 |

The simplest model performed best, likely because the dataset is small and the main relationships (e.g. higher glucose → higher risk) are fairly simple.

**Final model on the test set (154 patients):** ROC-AUC **0.824**, accuracy 73.4%.

| Threshold | Recall | Specificity | Missed diabetic | False alarms |
|---|---|---|---|---|
| 0.5 (default) | 0.741 | 0.730 | 14 | 27 |
| **0.4 (chosen for screening)** | **0.852** | 0.660 | **8** | 34 |

**Comparison with the original study:** Smith et al. (1988) reported about 76% sensitivity and specificity with an early neural network (ADAP). My model reaches 74.1% / 73.0% at the default threshold, which is very close. This suggests that the main limit is the data itself, not the algorithm.

## Most important features

**Glucose** is by far the strongest predictor (odds ratio 3.34 per standard deviation), followed by **BMI**, **Pregnancies** and **family history (DiabetesPedigreeFunction)**. These results agree with known risk factors for type 2 diabetes.

## Limitations

- Small, specific population (768 Pima women aged 21+): the model should not be applied to other groups without validation
- Data collected decades ago
- Almost half of the Insulin values are imputed
- Small test set (154 patients), so scores can vary with a different split
- Important risk factors (diet, physical activity, HbA1c) are not available

## How to run

```bash
git clone https://github.com/Kevinn213/pima-diabetes-prediction.git
cd pima-diabetes-prediction
pip install -r requirements.txt
```

Then open `pima_diabetes.ipynb` in Jupyter or VS Code and run all cells.

## Project structure

```
pima-diabetes-prediction/
├── README.md
├── requirements.txt
├── diabetes.csv            # dataset
└── pima_diabetes.ipynb     # full analysis
```

## References

- Smith, J.W., Everhart, J.E., Dickson, W.C., Knowler, W.C., & Johannes, R.S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. *Proceedings of the Annual Symposium on Computer Application in Medical Care*, 261–265. [PMC2245318](https://pmc.ncbi.nlm.nih.gov/articles/PMC2245318)
- Dataset: [Pima Indians Diabetes Database on Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
