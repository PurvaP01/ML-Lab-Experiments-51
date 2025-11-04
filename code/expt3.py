# expt3.py - Multiple Linear Regression example
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import os
os.makedirs('images', exist_ok=True)

data = {'EngineSize':[1.0,1.3,1.5,1.8,2.0,2.2,2.5,3.0,3.2,3.5],
        'Cylinders':[3,4,4,4,4,6,6,6,8,8],
        'FuelConsumption':[5.9,6.1,6.5,7.2,7.8,8.5,9.0,10.5,11.0,12.0],
        'CO2Emissions':[100,110,115,125,135,145,155,170,180,195]}
df = pd.DataFrame(data)
X = df[['EngineSize','Cylinders','FuelConsumption']]
y = df['CO2Emissions']
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model = LinearRegression()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)
print("MSE:", mean_squared_error(y_test,y_pred))
print("R2:", r2_score(y_test,y_pred))

# Plot actual vs predicted for test set
plt.figure(figsize=(6,4))
plt.plot(range(len(y_test)), y_test.values, marker='o', label='Actual')
plt.plot(range(len(y_pred)), y_pred, marker='x', label='Predicted')
plt.xlabel('Test sample'); plt.ylabel('CO2 Emissions')
plt.legend(); plt.title('Actual vs Predicted (CO2)')
plt.savefig('images/expt3_plot.png')
print("Saved images/expt3_plot.png")
