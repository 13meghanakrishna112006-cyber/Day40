import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv(r"C:\Users\gagan\OneDrive\Desktop\Internship\Day_41\StudentsPerformance.csv")

# Select features
X = df[['math score', 'reading score', 'writing score']]

# Elbow Method
wcss = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# Plot Elbow Graph
plt.figure()
plt.plot(range(1, 11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# Apply K-Means (try K=3 or based on elbow)
kmeans = KMeans(n_clusters=3, random_state=42)
y_kmeans = kmeans.fit_predict(X)

# Plot Clusters (using 2 features for visualization)
plt.figure()
plt.scatter(X['math score'], X['reading score'], c=y_kmeans)

# Plot Centroids
centroids = kmeans.cluster_centers_
plt.scatter(centroids[:, 0], centroids[:, 1], marker='X', s=200)

plt.title("Student Groups")
plt.xlabel("Math Score")
plt.ylabel("Reading Score")
plt.show()

# Print Centroids (Average scores of each group)
print("Centroids (Average Scores):")
print(centroids)