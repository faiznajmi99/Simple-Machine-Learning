# Simple-Machine-Learning
# STEP 1: Import libraries

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

from pathlib import Path

# STEP 2: Load dataset

file_path = (
    Path(__file__).parent.parent
    / "sales_performance_malaysia_sample.csv"
)

df = pd.read_csv(file_path)

# STEP 3: Prepare monthly sales

df["OrderDate"] = pd.to_datetime(df["OrderDate"])

monthly_sales = (
    df.set_index("OrderDate")["Sales_RM"]
    .resample("MS")
    .sum()
    .reset_index()
)

monthly_sales.columns = ["Month", "TotalSales"]

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ==========================================
# STEP 4: MONTHLY SALES FORECASTING
# ==========================================

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create MonthNumber
monthly_sales["MonthNumber"] = range(len(monthly_sales))

X = monthly_sales[["MonthNumber"]]
y = monthly_sales["TotalSales"]

# Split data chronologically
split_index = int(len(monthly_sales) * 0.75)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Train model
forecast_model = LinearRegression()
forecast_model.fit(X_train, y_train)

# Predict test data
y_pred = forecast_model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nMONTHLY SALES MODEL PERFORMANCE")
print("MAE: RM", round(mae, 2))
print("RMSE: RM", round(rmse, 2))
print("R-squared:", round(r2, 3))

# Train final model using all months
final_model = LinearRegression()
final_model.fit(X, y)

# Forecast next 3 months
last_month_number = len(monthly_sales)

future_months = pd.DataFrame({
    "MonthNumber": [
        last_month_number,
        last_month_number + 1,
        last_month_number + 2
    ]
})

future_months["ForecastSales"] = final_model.predict(
    future_months[["MonthNumber"]]
)

last_date = monthly_sales["Month"].max()

future_months["Month"] = [
    last_date + pd.DateOffset(months=i)
    for i in [1, 2, 3]
]

print("\nNEXT 3 MONTHS FORECAST")
print(future_months[["Month", "ForecastSales"]])


# ==========================================
# STEP 5: ACTUAL VS PREDICTED SALES
# ==========================================

comparison = pd.DataFrame({
    "Month": monthly_sales["Month"].iloc[split_index:].values,
    "ActualSales": y_test.values,
    "PredictedSales": y_pred
})

comparison["Difference"] = (
    comparison["ActualSales"] -
    comparison["PredictedSales"]
)

comparison["AbsoluteError"] = (
    comparison["Difference"].abs()
)

print("\nACTUAL VS PREDICTED MONTHLY SALES")
print(comparison.to_string(index=False))

# ==========================================
# STEP 6: VISUALISE MODEL ACCURACY
# ==========================================

plt.figure(figsize=(12, 6))

plt.plot(
    comparison["Month"],
    comparison["ActualSales"],
    marker="o",
    linewidth=2,
    label="Actual Sales"
)

plt.plot(
    comparison["Month"],
    comparison["PredictedSales"],
    marker="s",
    linestyle="--",
    linewidth=2,
    label="Predicted Sales"
)

plt.title("Actual vs Predicted Monthly Sales")
plt.xlabel("Month")
plt.ylabel("Sales (RM)")

plt.legend()
plt.grid(alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
