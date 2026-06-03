import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import AdaBoostRegressor

# ======================================
# LOAD DATA
# ======================================

df = pd.read_csv(
    "../data/diabetes.csv"
)

# ======================================
# FEATURES & TARGET
# ======================================
# In Kaggle diabetes dataset:
# target column is usually named "Outcome"

X = df.drop(
    "Outcome",
    axis=1
)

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
# SCALING
# ======================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ======================================
# MODEL
# ======================================

model = AdaBoostRegressor(
    n_estimators=100,
    learning_rate=1.0,
    random_state=42
)

# ======================================
# TRAIN MODEL
# ======================================

model.fit(
    X_train,
    y_train
)

# ======================================
# SAVE MODEL
# ======================================

joblib.dump(
    model,
    "../models/adaboost_diabetes.pkl"
)

joblib.dump(
    scaler,
    "../models/scaler.pkl"
)

print("Model Saved Successfully")