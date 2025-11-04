# expt8.py - Compare classifiers (Logistic, DT, RF, SVM, KNN) on Iris
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import os
os.makedirs('images', exist_ok=True)

iris = datasets.load_iris()
X = iris.data
y = iris.target
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=42,stratify=y)

models = {
    'Logistic': LogisticRegression(max_iter=200),
    'DecisionTree': DecisionTreeClassifier(),
    'RandomForest': RandomForestClassifier(),
    'SVM': SVC(),
    'KNN': KNeighborsClassifier()
}
results = []
for name, m in models.items():
    m.fit(X_train,y_train)
    y_pred = m.predict(X_test)
    results.append([name, accuracy_score(y_test,y_pred), precision_score(y_test,y_pred,average='macro'), recall_score(y_test,y_pred,average='macro')])

df = pd.DataFrame(results, columns=['Model','Accuracy','Precision','Recall'])
print(df)

# Save results table to csv and image
df.to_csv('images/expt8_results.csv', index=False)
plt.figure(figsize=(8,4))
df.set_index('Model')['Accuracy'].plot(kind='bar', ylim=(0,1))
plt.title('Model Accuracy Comparison'); plt.ylabel('Accuracy')
plt.savefig('images/expt8_plot.png')
print("Saved images/expt8_plot.png and images/expt8_results.csv")
