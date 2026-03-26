import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv(r"C:\Users\gagan\OneDrive\Desktop\Internship\Day_41\CC GENERAL.csv")

# Select features
X = df[['PURCHASES', 'PURCHASES_FREQUENCY']]

# -----------------------------
# Step A: Without Scaling
# -----------------------------
kmeans1 = KMeans(n_clusters=3, random_state=42)
y1 = kmeans1.fit_predict(X)

plt.figure()
plt.scatter(X['PURCHASES'], X['PURCHASES_FREQUENCY'], c=y1)
plt.scatter(kmeans1.cluster_centers_[:,0],
            kmeans1.cluster_centers_[:,1],
            marker='X', s=200)

plt.title("Without Scaling (Biased Clusters)")
plt.xlabel("PURCHASES")
plt.ylabel("PURCHASES_FREQUENCY")
plt.show()

# -----------------------------
# Step B: With Scaling
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans2 = KMeans(n_clusters=3, random_state=42)
y2 = kmeans2.fit_predict(X_scaled)

plt.figure()
plt.scatter(X_scaled[:,0], X_scaled[:,1], c=y2)
plt.scatter(kmeans2.cluster_centers_[:,0],
            kmeans2.cluster_centers_[:,1],
            marker='X', s=200)

plt.title("With Scaling (Balanced Clusters)")
plt.xlabel("PURCHASES (scaled)")
plt.ylabel("PURCHASES_FREQUENCY (scaled)")
plt.show()