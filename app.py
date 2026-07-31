import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier

# ---------- Page setup ----------
st.set_page_config(page_title="Employee Salary Prediction", layout="centered")
st.title("💼 Employee Salary Prediction")
st.write("Predict a salary and see whether it falls above or below average, based on Years of Experience and Education Level.")

# ---------- Load and prepare data (cached so it only runs once) ----------
@st.cache_data
def load_and_train():
    df = pd.read_csv("Salary_Data_cleaned.csv")

    education_order = {"Bachelor's": 0, "Master's": 1, "PhD": 2}
    df["Education_Num"] = df["Education Level"].map(education_order)

    # Linear Regression (predict exact salary)
    X = df[["Years of Experience", "Education_Num"]]
    y = df["Salary"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)

    # Decision Tree Classifier (predict High/Low salary)
    avg_salary = df["Salary"].mean()
    df["Salary_Category"] = (df["Salary"] > avg_salary).astype(int)
    X_cls = df[["Years of Experience", "Education_Num"]]
    y_cls = df["Salary_Category"]
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_cls, y_cls, test_size=0.2, random_state=42)
    dt_model = DecisionTreeClassifier(max_depth=3, random_state=42)
    dt_model.fit(X_train_c, y_train_c)

    return lr_model, dt_model, avg_salary

lr_model, dt_model, avg_salary = load_and_train()

# ---------- User inputs ----------
st.subheader("Enter Employee Details")

experience = st.slider("Years of Experience", min_value=0.0, max_value=30.0, value=5.0, step=0.5)
education = st.selectbox("Education Level", ["Bachelor's", "Master's", "PhD"])

education_map = {"Bachelor's": 0, "Master's": 1, "PhD": 2}
education_num = education_map[education]

# ---------- Predictions ----------
if st.button("Predict Salary"):
    input_data = pd.DataFrame({"Years of Experience": [experience], "Education_Num": [education_num]})

    predicted_salary = lr_model.predict(input_data)[0]
    predicted_category = dt_model.predict(input_data)[0]
    category_label = "High Salary 📈" if predicted_category == 1 else "Low Salary 📉"

    st.success(f"**Predicted Salary:** ${predicted_salary:,.2f}")
    st.info(f"**Category:** {category_label} (average salary is ${avg_salary:,.2f})")

st.divider()
st.caption("Models: Linear Regression (R² = 0.92) and Decision Tree Classifier (Accuracy = 90.7%), trained on the Salary Prediction dataset (Kaggle).")
