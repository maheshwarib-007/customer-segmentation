import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================
# CHALLENGE 01 — CLUSTERING LAB
# ==========================================

# 1. Generate Dataset In-Memory (No local storage / CSV download required)
np.random.seed(42)
n_samples = 200

customer_ids = np.arange(1, n_samples + 1)
genders = np.random.choice(["Male", "Female"], size=n_samples)
ages = np.random.randint(18, 70, size=n_samples)

# Creating behavioral groups for Mall Customers (Annual Income vs Spending Score)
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

print("Dataset Head:")
print(df.head())

# 2. Select Relevant Features
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

# 3. Scale the Data where appropriate
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Apply K-Means
optimal_k = 5  # Standard optimal number of clusters for this dataset
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)

# 5. Generate Cluster Labels
df["Cluster"] = kmeans.fit_predict(X_scaled)

print("\nDataset with Cluster Labels:")
print(df.head())

# 6. Visualize the Clusters
plt.figure(figsize=(8, 6))
sns.scatterplot(
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    data=df,
    palette="Set1",
    s=100,
)
plt.title("Challenge 01: K-Means Cluster Visualization")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend(title="Cluster")
plt.show()

# 7. Interpret the Characteristics of Each Cluster
print("\n--- Cluster Interpretations ---")
for cluster_id in range(optimal_k):
  cluster_data = df[df["Cluster"] == cluster_id]
  avg_inc = cluster_data["Annual Income (k$)"].mean()
  avg_spend = cluster_data["Spending Score (1-100)"].mean()
  print(
      f"Cluster {cluster_id}: Avg Income = ${avg_inc:.2f}k, Avg Spending"
      f" Score = {avg_spend:.2f}"
  )