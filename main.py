import pandas as pd
import numpy as np

# Step 1: Load Data
df = pd.read_excel("heart.xlsx")

print("First 5 rows:")
print(df.head())

print("\nColumns:")
print(df.columns)

# Step 2: Check Missing Values
print("\nMissing values:")
print(df.isnull().sum())

# Step 3: Split data
X = df.drop("target", axis=1)
y = df["target"]

# Step 4: Train-Test Split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 5: Scaling
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 6: Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

lr = LogisticRegression()
dt = DecisionTreeClassifier()
rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)

lr.fit(X_train, y_train)
dt.fit(X_train, y_train)
rf.fit(X_train, y_train)

# Step 7: Accuracy
print("\nAccuracy:")
print("Logistic:", lr.score(X_test, y_test))
print("Decision Tree:", dt.score(X_test, y_test))
print("Random Forest:", rf.score(X_test, y_test))

# Step 8: Confusion Matrix
from sklearn.metrics import confusion_matrix
print("\nConfusion Matrix (Random Forest):")
print(confusion_matrix(y_test, rf.predict(X_test)))

# Step 9: Classification Report
from sklearn.metrics import classification_report
print("\nClassification Report:")
print(classification_report(y_test, rf.predict(X_test)))
import matplotlib.pyplot as plt
import seaborn as sns

# Correlation Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()

# Target Distribution
sns.countplot(x='target', data=df)
plt.title("Heart Disease Distribution")
plt.show()
import pandas as pd

importance = rf.feature_importances_
features = X.columns

imp_df = pd.Series(importance, index=features).sort_values(ascending=False)

print("\nFeature Importance:")
print(imp_df)
sample = X.iloc[0].values.reshape(1, -1)
prediction = rf.predict(sample)

print("\nSample Prediction:", prediction)