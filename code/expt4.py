# expt4.py - Logistic Regression demo
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os
os.makedirs('images', exist_ok=True)

X = np.array([[1],[2],[3],[4],[5],[6],[7],[8],[9],[10]])
y = np.array([0,0,0,0,1,1,1,1,1,1])
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model = LogisticRegression()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test,y_pred))
print(classification_report(y_test,y_pred))

# Sigmoid curve plot
xx = np.linspace(0,11,200).reshape(-1,1)
probs = model.predict_proba(xx)[:,1]
plt.figure(figsize=(6,4))
plt.scatter(X, y, label='Data')
plt.plot(xx, probs, color='red', label='Predicted probability')
plt.xlabel('Study Hours'); plt.ylabel('P(pass)'); plt.title('Logistic Regression')
plt.legend(); plt.savefig('images/expt4_plot.png')
print("Saved images/expt4_plot.png")
