import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ==========================================
#  CAPSTONE: THE PATTERN DISCOVERY ENGINE
# ==========================================

# 1. Dataset Understanding & Preparation (In-Memory Generation)
np.random.seed(42)
n_samples = 200

customer_ids = np.arange(1, n_samples + 1)
genders = np.random.choice(["Male", "Female"], size=n_samples)
ages = np.random.randint(18, 70, size=n_samples)

# Creating behavioral groups for customer segmentation
inc1 = np.random.normal(25, 5, 40)
spend1 = np.random.normal(20, 8, 40)

inc2 = np.random.normal(25, 5, 40)
spend2 = np.random.normal(78, 8, 40)

inc3 = np.random.normal(85, 10, 40)
spend3 = np.random.normal(18, 8, 40)

inc4 = np.random.normal(88, 10, 40)
spend4 = np.random.normal(82, 8, 40)

inc5 = np.random.normal(55, 8, 40)
spend5 = np.random.normal(50, 8, 40)

incomes = np.clip(
    np.concatenate([inc1, inc2, inc3, inc4, inc5]), 15, 137
).round()
spending = np.clip(
    np.concatenate([spend1, spend2, spend3, spend4, spend5]), 1, 99
).round()

df = pd.DataFrame({
    "CustomerID": customer_ids,
    "Gender": genders,
    "Age": ages,
    "Annual Income (k$)": incomes,
    "Spending Score (1-100)": spending,
})

print("--- Dataset Preview ---")
print(df.head())

# 2. Feature Selection & Scaling (Data Preparation)
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Optimal K Analysis (Elbow Method & Silhouette Score)
inertia = []
K_values = range(2, 10)

print("\n--- Optimal K Analysis ---")
for k in K_values:
  kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
  kmeans.fit(X_scaled)
  inertia.append(kmeans.inertia_)
  score = silhouette_score(X_scaled, kmeans.labels_)
  print(f"K = {k} | Inertia: {kmeans.inertia_:.2f} | Silhouette: {score:.4f}")

# 4. K-Means Implementation (K=5)
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# 5. Cluster Visualization
plt.figure(figsize=(8, 6))
sns.scatterplot(
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    data=df,
    palette="Set1",
    s=100,
)
plt.title("Customer Segments using K-Means Clustering")
plt.savefig("cluster_visualization.png")
plt.show()

# 6. PCA Analysis (Dimensionality Reduction)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
explained_variance = pca.explained_variance_ratio_

print("\n--- PCA Analysis ---")
print(f"Explained Variance Ratio: {explained_variance}")
print(f"Total Information Retained: {sum(explained_variance) * 100:.2f}%")