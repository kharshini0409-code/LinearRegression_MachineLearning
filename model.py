import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ---------------------------
# Load dataset
# ---------------------------
df = pd.read_csv("House Price Prediction Dataset.csv")

# Drop ID column
df.drop("Id", axis=1, inplace=True)

# ---------------------------
# Handle missing values
# ---------------------------
for col in df.columns:
    if df[col].dtype == "object":
        df[col].fillna(df[col].mode()[0], inplace=True)
    else:
        df[col].fillna(df[col].median(), inplace=True)

# ---------------------------
# Separate features & target
# ---------------------------
X = df.drop("Price", axis=1)
y = df["Price"]

# ---------------------------
# One-hot encode categorical features
# ---------------------------
X = pd.get_dummies(X, drop_first=True)

# ---------------------------
# Remove zero-variance columns
# ---------------------------
X = X.loc[:, X.var() != 0]

# ---------------------------
# Train-test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# Feature scaling
# ---------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------
# Train model
# ---------------------------
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# ---------------------------
# Evaluation
# ---------------------------
y_pred = model.predict(X_test_scaled)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n📊 MODEL PERFORMANCE")
print("-------------------")
print(f"R² Score : {r2:.3f}")
print(f"MAE      : {mae:.2f}")
print(f"RMSE     : {rmse:.2f}")

# ---------------------------
# Save model artifacts
# ---------------------------
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(X.columns, open("columns.pkl", "wb"))

print("\n✅ Model trained & saved successfully")
