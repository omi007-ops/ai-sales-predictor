import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

data = pd.read_csv("sales_dataset_1000_rows.csv")
data['date'] = pd.to_datetime(data['date'])

data['day'] = data['date'].dt.day
data['month'] = data['date'].dt.month
data['year'] = data['date'].dt.year
data['is_weekend'] = data['is_weekend'].astype(int)
data['festival'] = data['festival'].astype('category').cat.codes

data['sales_per_customer'] = data['sales'] / data['customers']
data['prev_day_sales'] = data['sales'].shift(1)
data.fillna(method='bfill', inplace=True)

features = [
    'customers','discount_percent','ad_spend','stock_level',
    'temperature','rainfall','festival','is_weekend',
    'day','month','prev_day_sales'
]

X = data[features]
y = data['sales']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel Performance:")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

future_data = X.tail(7)
future_predictions = model.predict(future_data)

print("\nNext 7 Days Prediction:")
for i, val in enumerate(future_predictions):
    print(f"Day {i+1}: ₹{int(val)}")

plt.figure()
plt.plot(y_test.values[:50], label='Actual')
plt.plot(y_pred[:50], label='Predicted')
plt.legend()
plt.title("Actual vs Predicted Sales")
plt.show()

print("\nBusiness Insights:")
print("Average Sales:", int(data['sales'].mean()))
print("Max Sales:", int(data['sales'].max()))
print("Min Sales:", int(data['sales'].min()))
