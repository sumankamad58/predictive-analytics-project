# 📊 Predictive Analytics Using Historical Data

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score


# Step 1: Create Sample Dataset
data = {
    "Date": pd.date_range(start="2023-01-01", periods=50, freq='D'),
    "Sales": np.random.randint(100, 500, 50)
}

df = pd.DataFrame(data)


# Step 2: Data Preprocessing
df["Date"] = pd.to_datetime(df["Date"])
df["Days"] = (df["Date"] - df["Date"].min()).dt.days

# Features and Target
X = df[["Days"]]
y = df["Sales"]


# Step 3: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# Step 4: Build Model
model = LinearRegression()
model.fit(X_train, y_train)


# Step 5: Prediction
y_pred = model.predict(X_test)

# Step 6: Evaluation
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("📊 Model Evaluation:")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 2))

# Step 7: Future Prediction
future_days = np.array(range(50, 60)).reshape(-1, 1)
future_sales = model.predict(future_days)

print("\n📈 Future Predictions:")
for i, sale in enumerate(future_sales):
    print(f"Day {50+i}: {round(sale,2)}")

# Step 8: Visualization
plt.figure(figsize=(10,5))
plt.scatter(X, y, label="Actual Data")
plt.plot(X_test, y_pred, label="Predicted Line")
plt.xlabel("Days")
plt.ylabel("Sales")
plt.title("Sales Prediction using Linear Regression")
plt.legend()
plt.show()