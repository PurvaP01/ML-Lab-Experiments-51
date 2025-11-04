# expt2.py - Simple Linear Regression example
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import os

os.makedirs('images', exist_ok=True)

data = {'YearsExperience':[1,2,3,4,5,6,7,8,9,10],
        'Salary':[35000,40000,45000,50000,60000,65000,70000,75000,80000,85000]}
df = pd.DataFrame(data)
X = df[['YearsExperience']]
y = df['Salary']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model = LinearRegression()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)

print("Intercept:", model.intercept_)
print("Coefficient:", model.coef_)
print("MSE:", mean_squared_error(y_test,y_pred))
print("R2:", r2_score(y_test,y_pred))

# Plot
plt.figure(figsize=(6,4))
plt.scatter(X, y, color='blue', label='Data')
plt.plot(X, model.predict(X), color='red', label='Regression line')
plt.xlabel('YearsExperience'); plt.ylabel('Salary'); plt.title('Simple Linear Regression')
plt.legend()
plt.savefig('images/expt2_plot.png')
print("Saved images/expt2_plot.png")
