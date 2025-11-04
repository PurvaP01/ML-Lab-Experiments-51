# expt5.py - SVM classification and decision region (Iris 2 features)
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import os
os.makedirs('images', exist_ok=True)

iris = datasets.load_iris()
X = iris.data[:, :2]
y = iris.target
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model = SVC(kernel='linear',probability=True)
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test,y_pred))
print(classification_report(y_test,y_pred))

# decision regions
x_min, x_max = X[:,0].min()-1, X[:,0].max()+1
y_min, y_max = X[:,1].min()-1, X[:,1].max()+1
xx,yy = np.meshgrid(np.linspace(x_min,x_max,200), np.linspace(y_min,y_max,200))
Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
plt.figure(figsize=(6,4))
plt.contourf(xx,yy,Z,alpha=0.3,cmap=plt.cm.coolwarm)
plt.scatter(X[:,0],X[:,1],c=y,cmap=plt.cm.coolwarm,edgecolors='k')
plt.xlabel('Sepal length'); plt.ylabel('Sepal width'); plt.title('SVM Decision Regions')
plt.savefig('images/expt5_plot.png')
print("Saved images/expt5_plot.png")
