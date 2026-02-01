import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# --- LOAD DATA ---
X_scaled = np.load('X_scaled.npy')
y = np.load('y.npy')
df = pd.read_csv('cleaned_data.csv')

# --- 1. PCA ---
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
plt.figure(figsize=(8,5))
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=df['Target'])
plt.title("PCA: Chemical Space Map")
plt.savefig('pca_plot.png')
print("SUCCESS: PCA plot saved as pca_plot.png")

# --- 2. MLR & PLS ---
mlr = LinearRegression().fit(X_scaled, y)
pls = PLSRegression(n_components=3).fit(X_scaled, y)
print(f"MLR R² Score: {mlr.score(X_scaled, y):.4f}")
print(f"PLS R² Score: {r2_score(y, pls.predict(X_scaled)):.4f}")

# --- 3. RANDOM FOREST ---
rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_scaled, y)
print("RF Analysis Complete.")
