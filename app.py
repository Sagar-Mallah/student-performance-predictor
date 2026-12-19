"""Student Performance Prediction System
Run with:  streamlit run app.py
"""
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_FILE = "student_performance.csv"
MODEL_FILE = "best_model.joblib"
TARGET = "final_marks"
NUMERIC = ["study_hours", "attendance", "previous_marks", "sleep_hours",
           "assignments_done", "internet_access", "extra_curricular"]
CATEGORICAL = ["parental_support"]

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)


def build_pipeline(model):
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("model", model)])


@st.cache_resource
def train_models():
    """Train two models, compare them, and keep the better one."""
    df = load_data()
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    }
    results, fitted = [], {}
    for name, model in candidates.items():
        pipe = build_pipeline(model).fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results.append({
            "Model": name,
            "R2 Score": r2_score(y_test, pred),
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        })
        fitted[name] = (pipe, pred)

    results_df = pd.DataFrame(results).sort_values("R2 Score", ascending=False).reset_index(drop=True)
    best_name = results_df.loc[0, "Model"]
    best_pipe, best_pred = fitted[best_name]
    joblib.dump(best_pipe, MODEL_FILE)
    return results_df, best_name, best_pipe, y_test.values, best_pred


def grade_from_marks(m):
    if m >= 85:
        return "A (Excellent)"
    if m >= 70:
        return "B (Good)"
    if m >= 55:
        return "C (Average)"
    if m >= 40:
        return "D (Needs improvement)"
    return "F (At risk)"


def suggestions(v):
    tips = []
    if v["study_hours"] < 3:
        tips.append("Increase daily study time to at least 3-4 hours.")
    if v["attendance"] < 75:
        tips.append("Improve class attendance; aim for 80% or more.")
    if v["assignments_done"] < 70:
        tips.append("Complete assignments regularly; they strongly support final marks.")
    if v["sleep_hours"] < 6:
        tips.append("Get 7-8 hours of sleep to improve focus and retention.")
    if not tips:
        tips.append("Great habits! Keep up the consistency.")
    return tips


# ------------------------------------------------------------------ UI
st.title("🎓 Student Performance Prediction System")
st.caption("Machine Learning app that predicts a student's final marks from study habits.")

if not os.path.exists(DATA_FILE):
    st.error(f"'{DATA_FILE}' not found. Run `python generate_dataset.py` first.")
    st.stop()

df = load_data()
results_df, best_name, best_pipe, y_test, y_pred = train_models()

tab_predict, tab_eda, tab_model = st.tabs(["🔮 Predict", "📊 Data Explorer", "🤖 Model Performance"])

with tab_predict:
    st.subheader("Enter student details")
    c1, c2 = st.columns(2)
    with c1:
        study_hours = st.slider("Study hours per day", 0.0, 10.0, 4.0, 0.5)
        attendance = st.slider("Attendance (%)", 30.0, 100.0, 80.0, 1.0)
        previous_marks = st.slider("Previous exam marks (%)", 20.0, 100.0, 65.0, 1.0)
        assignments_done = st.slider("Assignments completed (%)", 0.0, 100.0, 75.0, 1.0)
    with c2:
        sleep_hours = st.slider("Sleep hours per day", 3.0, 10.0, 7.0, 0.5)
        parental_support = st.selectbox("Parental support", ["Low", "Medium", "High"], index=1)
        internet_access = st.radio("Internet access at home", ["Yes", "No"], horizontal=True)
        extra_curricular = st.radio("Extra-curricular activities", ["Yes", "No"], horizontal=True)

    if st.button("Predict final marks", type="primary"):
        values = {
            "study_hours": study_hours, "attendance": attendance,
            "previous_marks": previous_marks, "sleep_hours": sleep_hours,
            "assignments_done": assignments_done,
            "internet_access": int(internet_access == "Yes"),
            "extra_curricular": int(extra_curricular == "Yes"),
            "parental_support": parental_support,
        }
        marks = float(np.clip(best_pipe.predict(pd.DataFrame([values]))[0], 0, 100))
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted final marks", f"{marks:.1f} / 100")
        m2.metric("Expected grade", grade_from_marks(marks))
        m3.metric("Model used", best_name)
        st.progress(int(marks))
        st.markdown("**Suggestions**")
        for tip in suggestions(values):
            st.write(f"- {tip}")

with tab_eda:
    st.subheader("Dataset preview")
    st.dataframe(df.head(20), width="stretch")
    st.write(f"Rows: **{df.shape[0]}**, Columns: **{df.shape[1]}**")
    col_a, col_b = st.columns(2)
    with col_a:
        fig, ax = plt.subplots()
        sns.histplot(df[TARGET], kde=True, ax=ax, color="#4c72b0")
        ax.set_title("Distribution of final marks")
        st.pyplot(fig)
    with col_b:
        fig, ax = plt.subplots()
        sns.heatmap(df.select_dtypes("number").corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
        ax.set_title("Correlation heatmap")
        st.pyplot(fig)
    feature = st.selectbox("Compare a feature with final marks", NUMERIC[:5])
    fig, ax = plt.subplots()
    sns.regplot(data=df, x=feature, y=TARGET, scatter_kws={"alpha": 0.3}, ax=ax)
    st.pyplot(fig)

with tab_model:
    st.subheader("Model comparison (80/20 train-test split)")
    st.dataframe(results_df.style.format({"R2 Score": "{:.3f}", "MAE": "{:.2f}", "RMSE": "{:.2f}"}),
                 width="stretch")
    st.success(f"Best model: **{best_name}** (saved as {MODEL_FILE})")
    fig, ax = plt.subplots()
    ax.scatter(y_test, y_pred, alpha=0.5, color="#55a868")
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
    ax.set_xlabel("Actual marks")
    ax.set_ylabel("Predicted marks")
    ax.set_title(f"Actual vs Predicted ({best_name})")
    st.pyplot(fig)
