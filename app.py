import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Title
st.title("❤️ Heart Disease Prediction Dashboard")

# Load dataset
df = pd.read_excel("heart.xlsx")

# Split data
X = df.drop("target", axis=1)
y = df["target"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

st.subheader("Enter Patient Details")

# Input fields
age = st.slider("Age", 20, 80, 50)
sex = st.selectbox("Sex (0 = Female, 1 = Male)", [0, 1])
cp = st.slider("Chest Pain Type", 0, 3, 1)
trestbps = st.slider("Resting BP", 90, 200, 120)
chol = st.slider("Cholesterol", 100, 400, 200)

# Add more if needed
features = [[age, sex, cp, trestbps, chol] + [0]*(X.shape[1]-5)]

# Predict
if st.button("Predict"):
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)

    if prediction[0] == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk")