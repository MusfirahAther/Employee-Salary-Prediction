# Accuracy Report — Employee Salary Prediction

## Dataset
- Source: Salary Prediction Dataset (Kaggle)
- Original size: 375 rows, 6 columns
- After cleaning: 372 rows (2 rows with missing values removed, 1 row with an invalid salary value of 350 removed)

## Data Cleaning Summary
| Step | Result |
|---|---|
| Missing values | 2 rows fully empty — removed |
| Outlier detection (IQR method) | 0 outliers found (IQR bounds too wide due to salary spread) |
| Outlier detection (manual domain check) | 1 outlier found — Salary = 350 (likely a data entry error for 35,000) — removed |
| Multicollinearity | Age and Years of Experience correlated at 0.98 — dropped Age, kept Years of Experience |

## Features Used
- **Years of Experience** (numeric)
- **Education Level** (converted to numeric: Bachelor's=0, Master's=1, PhD=2)

## Model 1: Linear Regression (Regression Task)
**Goal:** Predict exact Salary value

| Metric | Score |
|---|---|
| Mean Absolute Error (MAE) | 9,833.09 |
| Root Mean Squared Error (RMSE) | 14,006.33 |
| R² Score | 0.9229 (92.3%) |

**Model equation:**
Salary ≈ 5,907.33 × (Years of Experience) + 13,347.71 × (Education Level) + 34,317.64

**Interpretation:** The model explains about 92.3% of the variation in salary using only Experience and Education. On average, predictions are off by about $9,833.

## Model 2: Decision Tree Classifier (Classification Task)
**Goal:** Predict whether salary is High (above average) or Low (below average)
Average salary used as the cutoff: $100,846.77

| Metric | Score |
|---|---|
| Accuracy | 0.9067 (90.7%) |

**Confusion Matrix**
|  | Predicted Low | Predicted High |
|---|---|---|
| **Actual Low** | 37 | 7 |
| **Actual High** | 0 | 31 |

**Classification Report**
| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Low Salary | 1.00 | 0.84 | 0.91 |
| High Salary | 0.82 | 1.00 | 0.90 |

**Interpretation:** The model correctly classifies 90.7% of employees. It never misses an actual high earner (Recall = 1.00 for High Salary) but occasionally mislabels a lower earner as High (Precision = 0.82 for High Salary).

## Conclusion
Both models perform well given only two input features. Years of Experience is the strongest predictor of salary, followed by Education Level. The EDA step was critical — an automated statistical method (IQR) failed to catch a clear data-entry error that a simple manual domain check identified immediately, highlighting the importance of combining statistical and common-sense checks in real-world data cleaning.
