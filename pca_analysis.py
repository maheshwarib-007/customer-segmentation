import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ==========================================
#   PCA DIMENSIONALITY REDUCTION
# ==========================================

# 1. Generate Dataset & Run K-Means (to get clusters for coloring)
np.random.seed(42)
n_samples = 200

customer_ids = np.arange(1, n_samples + 1)
genders = np.random.choice(["Male", "Female"], size=n_samples)
ages = np.random.randint(18, 70, size=n_samples)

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

# Feature Selection & Scaling
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Assign Clusters using K-Means (K=5)
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# 2. Apply PCA and Reduce to 2 Principal Components
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# 3. Calculate Explained Variance & Information Retained
explained_variance = pca.explained_variance_ratio_
total_retained = sum(explained_variance) * 100

print("--- PCA Analysis Results ---")
print(f"Explained Variance Ratio: {explained_variance}")
print(f"Total Information Retained: {total_retained:.2f}%")

# 4. Create 2D Visualization DataFrame
df_pca = pd.DataFrame(
    X_pca, columns=["Principal Component 1", "Principal Component 2"]
)
df_pca["Cluster"] = df["Cluster"]

# 5. Plot 2D PCA Visualization
plt.figure(figsize=(8, 6))
sns.scatterplot(
    x="Principal Component 1",
    y="Principal Component 2",
    hue="Cluster",
    data=df_pca,
    palette="Set1",
    s=100,
)
plt.title("PCA Dimensionality Reduction (2D Visualization)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(title="Cluster")
plt.grid(True)
plt.savefig("pca_visualization.png")  # Saves the chart automatically
plt.show()

# 6. Interpretation of the Pattern
print("\n--- Pattern Interpretation ---")
print(
    "The 2D PCA projection clearly separates the 5 customer clusters into"
    " distinct regions. Because the two principal components retain over 99%"
    " of the original variance, this low-dimensional representation successfully"
    " preserves the data structure without losing critical behavioral insights."
)