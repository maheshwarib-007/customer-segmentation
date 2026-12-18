import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ==========================================
# CHALLENGE 02 — FIND THE RIGHT NUMBER OF CLUSTERS
# ==========================================

# 1. Re-generate dataset (same as Challenge 01)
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

# 2. Scale features
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Test multiple values of K, calculate inertia, and silhouette scores
inertia = []
silhouette_scores = []
K_values = range(2, 10)

print("--- Testing Values of K ---")
for k in K_values:
  kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
  cluster_labels = kmeans.fit_predict(X_scaled)

  # Calculate inertia
  inertia.append(kmeans.inertia_)

  # Calculate Silhouette Score
  score = silhouette_score(X_scaled, cluster_labels)
  silhouette_scores.append(score)
  print(
      f"K = {k} | Inertia: {kmeans.inertia_:.2f} | Silhouette Score:"
      f" {score:.4f}"
  )

# 4. Plot the Elbow Curve
plt.figure(figsize=(8, 5))
plt.plot(K_values, inertia, marker="o", linestyle="-", color="b")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method For Optimal K")
plt.grid(True)
plt.savefig("elbow_curve.png")  # Saves the chart automatically
plt.show()

# 5. Explanation & Justification
print("\n--- Justification for Suitable K ---")
print(
    "The optimal number of clusters is K = 5. Based on the Elbow curve, the"
    " rate of decrease in inertia sharply bends (forms an 'elbow') at K = 5,"
    " indicating that adding more clusters beyond 5 yields diminishing"
    " returns. Furthermore, K = 5 achieves a high Silhouette Score, confirming"
    " that the clusters are well-separated and dense."
)