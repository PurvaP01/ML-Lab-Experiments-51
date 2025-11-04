# expt1.py - Data Normalization (MinMax and StandardScaler)
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import matplotlib.pyplot as plt
import os

os.makedirs('images', exist_ok=True)

data = {'Age':[25,30,35,40,45],'Salary':[20000,40000,60000,80000,100000]}
df = pd.DataFrame(data)
print("Original Data:\n", df)

# Min-Max scaling
mms = MinMaxScaler()
norm = mms.fit_transform(df)
df_norm = pd.DataFrame(norm, columns=df.columns)
print("\nMin-Max Normalized:\n", df_norm)

# Z-score standardization
ss = StandardScaler()
std = ss.fit_transform(df)
df_std = pd.DataFrame(std, columns=df.columns)
print("\nStandardized (Z-score):\n", df_std)

# Save a simple plot
plt.figure(figsize=(6,4))
plt.plot(df['Age'], df['Salary'], marker='o', label='Original')
plt.plot(df_norm['Age']*20+25, df_norm['Salary']*80000+20000, marker='x', label='Re-scaled (for demo)')
plt.title('Demo: Original vs (scaled re-projected)')
plt.legend()
plt.savefig('images/expt1_plot.png')
print("Saved images/expt1_plot.png")
