# Employee Salary Prediction — Mini Project

A complete machine learning workflow project: data visualization, exploratory data analysis (EDA), and two predictive models (Linear Regression and Decision Tree Classifier) built on the Salary Prediction dataset.

## Project Structure
```
├── Employee_Salary_Prediction.ipynb   # Full notebook: EDA, visualization, model training, evaluation
├── Salary_Data.csv                    # Original dataset
├── Salary_Data_cleaned.csv            # Cleaned dataset (after EDA)
├── Accuracy_Report.md                 # Model performance summary
├── matplotlib_overview.png            # Static visualization (4 charts)
├── plotly_experience_vs_salary.html   # Interactive visualization
├── linear_regression_results.png      # Actual vs Predicted salary chart
├── decision_tree.png                  # Decision tree structure diagram
└── README.md                          # This file
```

## Objective
Learn the complete ML workflow — data visualization, EDA, ML basics, and model training — by building a real prediction model.

## Dataset
[Salary Prediction Dataset](https://www.kaggle.com/datasets/rkiattisak/salaly-prediction-for-beginer) from Kaggle — includes Age, Gender, Education Level, Job Title, Years of Experience, and Salary for 375 employees.

## Workflow
1. **Data Visualization** — Matplotlib (histogram, scatter, bar, boxplot) and Plotly (interactive scatter)
2. **EDA** — handled missing values, detected outliers (both statistical IQR method and manual domain check), correlation analysis, feature selection
3. **ML Basics** — supervised learning, regression vs classification
4. **Model Training**:
   - **Linear Regression** → predicts exact salary (Regression)
   - **Decision Tree Classifier** → predicts High/Low salary category (Classification)

## Results
| Model | Metric | Score |
|---|---|---|
| Linear Regression | R² Score | 0.9229 |
| Decision Tree Classifier | Accuracy | 90.7% |

See `Accuracy_Report.md` for full details.

## How to Run
```bash
pip install pandas numpy matplotlib plotly scikit-learn jupyter
jupyter notebook Employee_Salary_Prediction.ipynb
```

## Tools Used
Python, Pandas, NumPy, Matplotlib, Plotly, Scikit-learn, Jupyter Notebook
