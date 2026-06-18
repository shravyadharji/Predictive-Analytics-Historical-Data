# ============================================
# Predictive Analytics Using Historical Data
# Author: Shravya
# ============================================

# -----------------------------
# Import Required Libraries
# -----------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("data/advertising.csv")


# -----------------------------
# Explore Dataset
# -----------------------------
print(df.head())
print(df.info())
print(df.isnull().sum())
print(df.describe())


# -----------------------------
# Data Preprocessing
# -----------------------------
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']


# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# -----------------------------
# Train Linear Regression Model
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

print("Model trained successfully!")


# -----------------------------
# Make Predictions
# -----------------------------
predictions = model.predict(X_test)

print(predictions[:10])


# -----------------------------
# Evaluate Model
# -----------------------------
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Mean Absolute Error:", mae)
print("R2 Score:", r2)


# -----------------------------
# Visualize Predictions
# -----------------------------
plt.figure(figsize=(8,6))
plt.scatter(y_test, predictions, label="Predictions")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color='red',
    linewidth=2,
    label='Ideal Prediction'
)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.legend()
plt.grid(True)

plt.savefig("images/actual_vs_predicted_sales.png")
plt.show()