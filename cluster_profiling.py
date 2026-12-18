import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================
# CHALLENGE 04 — CLUSTER PROFILING
# ==========================================

# 1. Generate Dataset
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

# Feature Selection, Scaling & K-Means (K=5)
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# 2. Calculate and Compare Relevant Statistics per Cluster
print("--- CLUSTER PROFILING STATISTICS ---")
profile_names = {
    0: "Standard / Average Customers",
    1: "Careless / Impulse Buyers",
    2: "High-Value / Target Customers",
    3: "Budget / Conservative Customers",
    4: "Prudent High-Earners",
}

summary_table = []
for cid in range(5):
  c_data = df[df["Cluster"] == cid]
  avg_inc = c_data["Annual Income (k$)"].mean()
  avg_spend = c_data["Spending Score (1-100)"].mean()
  profile = profile_names.get(cid, "Custom Group")

  summary_table.append({
      "Cluster": f"Cluster {cid}",
      "Avg. Income ($k)": round(avg_inc, 2),
      "Avg. Spending Score": round(avg_spend, 2),
      "Profile Interpretation": profile,
  })

summary_df = pd.DataFrame(summary_table)
print(summary_df.to_string(index=False))