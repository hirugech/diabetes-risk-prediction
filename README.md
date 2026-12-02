# Diabetes Risk Prediction (CDC BRFSS 2015)

Predicting whether a person has diabetes or prediabetes from 21 health and lifestyle indicators, using a balanced subset of the CDC's 2015 Behavioral Risk Factor Surveillance System (BRFSS) survey.
Data Mining course project, University of Messina (May – June 2025).

**Final model:** tuned Random Forest, **74.2% accuracy** and **80% recall for diabetic cases** on a held-out test set of 6,906 people.

## Problem

Diabetes often goes undiagnosed. A model that flags higher-risk people from simple survey answers (blood pressure, BMI, general health, age and so on) could help target screening. For this use case, **recall on the diabetic class** matters most: missing a diabetic case is worse than a false alarm.

## Data

- 70,692 survey responses, 50/50 balanced between diabetic and non-diabetic
- 21 features: binary indicators (e.g. `HighBP`, `HighChol`, `Smoker`), ordinal scales (`GenHlth`, `Age`, `Education`, `Income`) and counts (`BMI`, `MentHlth`, `PhysHlth`)
- 1,635 duplicate rows removed, leaving 69,057

## Pipeline

1. **Data checks:** missing values, binary and ordinal value ranges, class balance
2. **Cleaning:** removed duplicates; replaced `BMI` outliers (IQR rule) with the median; capped `MentHlth` and `PhysHlth` at the 95th percentile
3. **Scaling:** standardised the continuous features
4. **EDA:** distributions, class-wise feature means, correlation heatmap
5. **Split:** stratified 80 / 10 / 10 train / validation / test
6. **Baselines:** Logistic Regression and Random Forest, compared on the validation set
7. **Tuning:** `GridSearchCV` with 3-fold cross-validation over 24 Random Forest settings (best: 200 trees, `max_depth=10`)
8. **Final evaluation:** retrained on train + validation, evaluated once on the untouched test set
9. **Interpretation:** feature importance and ROC curve

## Results

Validation set (6,906 people):

| Model | Accuracy | Recall (diabetic) | F1 (diabetic) |
| --- | --- | --- | --- |
| Logistic Regression | 75.5% | 77.8% | 0.763 |
| Random Forest (default) | 73.4% | 77.2% | 0.747 |

Test set, tuned Random Forest (6,906 people):

| Accuracy | Precision (diabetic) | Recall (diabetic) | F1 (diabetic) |
| --- | --- | --- | --- |
| **74.2%** | 72.3% | **79.9%** | **0.759** |

The tuned Random Forest was chosen because it gives the highest recall for diabetic cases.

<p align="center">
  <img src="images/confusion_matrix_test.png" alt="Confusion matrix on the test set" width="380">
</p>

**Most important risk factors:** general health rating, high blood pressure, BMI, age and high cholesterol.

<p align="center">
  <img src="images/feature_importance.png" alt="Random Forest feature importance" width="620">
</p>

## Limitations and next steps

- The ROC curve in the notebook (AUC ≈ 0.85) is plotted on the validation set, which was also used to train the final model, so it is optimistic. Computing it on the test set would give a fair figure.
- The scaler is fitted before the train/test split. Fitting it on the training data only, inside a scikit-learn `Pipeline`, would avoid information leaking from test to train.
- The dataset is a balanced 50/50 sample. Real-world prevalence is much lower, so precision would drop in practice; the decision threshold should be tuned for the target population.
- Gradient boosting (e.g. XGBoost, LightGBM) and SHAP explanations are natural next steps.

## Repository structure

```
diabetes-risk-prediction/
├── data/          # dataset is not included (see data/README.md)
├── images/        # figures exported from the notebook
├── notebooks/
│   └── diabetes_risk_prediction.ipynb
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/hirugech/diabetes-risk-prediction.git
cd diabetes-risk-prediction
pip install -r requirements.txt
# download the CSV into data/ (see data/README.md)
jupyter notebook notebooks/diabetes_risk_prediction.ipynb
```

## Author

**Hirut Getachew Regassa**, MSc Data Science student, University of Messina
[LinkedIn](https://www.linkedin.com/in/hirut-getachew)
