import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.ensemble import AdaBoostRegressor

# ======================================
# PAGE CONFIG
# ======================================

st.set_page_config(
    page_title="Diabetes Prediction (AdaBoost)",
    page_icon="🩺",
    layout="wide"
)

# ======================================
# LOAD CSS
# ======================================

def load_css(file_name):

    with open(file_name) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css("style.css")

# ======================================
# LOAD DATA (DIABETES DATASET)
# ======================================

df = pd.read_csv("data/diabetes.csv")

# ======================================
# FEATURES & TARGET
# ======================================

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# ======================================
# TRAIN TEST SPLIT
# ======================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ======================================
# LOAD MODEL & SCALER
# ======================================

model = joblib.load("models/adaboost_diabetes.pkl")
scaler = joblib.load("models/scaler.pkl")

# ======================================
# SCALE DATA
# ======================================

X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ======================================
# PREDICTIONS
# ======================================

y_pred = model.predict(X_test_scaled)

# ======================================
# METRICS
# ======================================

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# ======================================
# HEADER
# ======================================

st.markdown("""
<div class="main-header">

<h1>🩺 Diabetes Prediction Dashboard</h1>

<p>
AdaBoost Regressor on Kaggle Diabetes Dataset
</p>

</div>
""", unsafe_allow_html=True)

# ======================================
# SIDEBAR HYPERPARAMETERS (OPTIONAL TRAINING VIEW)
# ======================================

st.sidebar.title("⚙️ Model Info")

st.sidebar.write("Using Pretrained AdaBoost Model")

# ======================================
# USER INPUT SECTION
# ======================================

st.sidebar.title("📊 Predict Diabetes Outcome")

feature_inputs = []

for col in X.columns:

    value = st.sidebar.slider(
        col,
        float(df[col].min()),
        float(df[col].max()),
        float(df[col].mean())
    )

    feature_inputs.append(value)

# ======================================
# PREDICTION BUTTON
# ======================================

if st.sidebar.button("Predict Outcome"):

    input_data = np.array([feature_inputs])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    st.sidebar.markdown(
        f"""
        <div class="prediction-box">

        Predicted Outcome

        <br><br>

        <h1>{prediction:.0f}</h1>

        </div>
        """,
        unsafe_allow_html=True
    )

# ======================================
# DASHBOARD SECTION
# ======================================

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("📊 Dataset Summary")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Rows", df.shape[0])
c2.metric("Columns", df.shape[1])
c3.metric("Avg Glucose", f"{df['Glucose'].mean():.2f}")
c4.metric("R² Score", f"{r2:.2f}")

st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# DATA PREVIEW
# ======================================

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("📋 Dataset Preview")

st.dataframe(df.head(10))

st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# HEATMAP
# ======================================

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("🔥 Correlation Heatmap")

fig, ax = plt.subplots(figsize=(10,6))

sns.heatmap(df.corr(), annot=True, cmap="coolwarm")

st.pyplot(fig)

st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# OUTCOME DISTRIBUTION
# ======================================

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("📈 Outcome Distribution")

fig, ax = plt.subplots(figsize=(8,5))

sns.countplot(x=df["Outcome"], palette="viridis")

st.pyplot(fig)

st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# ACTUAL VS PREDICTED
# ======================================

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("📉 Actual vs Predicted")

fig, ax = plt.subplots(figsize=(8,5))

ax.scatter(y_test, y_pred, color="brown")

ax.set_xlabel("Actual")
ax.set_ylabel("Predicted")

st.pyplot(fig)

st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# METRICS
# ======================================

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("📊 Evaluation Metrics")

m1, m2, m3 = st.columns(3)

m1.metric("MAE", f"{mae:.2f}")
m2.metric("RMSE", f"{rmse:.2f}")
m3.metric("R² Score", f"{r2:.2f}")

st.markdown('</div>', unsafe_allow_html=True)