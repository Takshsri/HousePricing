import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import train_test_split
import joblib
from sklearn.ensemble import RandomForestRegressor


data = pd.read_csv('house_prices_dataset.csv')

print(data)

X = data[['Bedrooms','Crime_Rate','Age_of_House','Distance_to_CityCenter_km']]

y = data['Price_in_Lakhs']
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model = RandomForestRegressor(n_estimators=200, random_state=42)
print(data.describe())
print(data.corr())
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test,y_pred)
mse = mean_squared_error(y_test,y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test,y_pred)
print(f"MAE:{mae:.2f}")
print(f"MSE:{mse:.2f}")
print(f"RMSE:{rmse:.2f}")
print(f"R2 score:{r2:.2f}")
joblib.dump(model,"model.pkl")


print("Model save as model.pkl")