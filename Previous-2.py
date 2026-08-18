# Import necessary library

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score

# Create Synthetic dataset
X, y_true = make_blobs(
    n_samples=600,
    centers=[[0,0],[5,5],[0,6]],
    cluster_std=[.4,1.2,.6],
    random_state=42,
)

# K-Means
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)
kmeans_labels = kmeans.fit_predict(X)
print(kmeans_labels)

# GMM
gmm = GaussianMixture(
    random_state=42,
    n_components=3
)
gmm_labels = gmm.fit_predict(X)
print(gmm_labels)

# Calculate ARI
kmeans_ari = adjusted_rand_score(y_true, kmeans_labels)
gmm_ari = adjusted_rand_score(y_true, gmm_labels)

print(kmeans_ari)
print(gmm_ari)

agreement_ari = adjusted_rand_score(kmeans_labels, gmm_labels)
print(agreement_ari)


# Plot the data 
plt.figure(figsize=(12,8))
plt.subplot(1,2,1)
plt.scatter(
    X[:,0],
    X[:,1],
    c=kmeans_labels,
    s=30,
    cmap='viridis',
)

plt.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    marker='X',
    c='red',
    s=200,
    label = 'centroids'
)

plt.title("K-Means Clustering")
plt.xlabel("Feature-1")
plt.ylabel("Feature-2")
plt.grid(True)
plt.legend()
plt.tight_layout()

# GMM Plot
plt.subplot(1,2,2)
plt.scatter(
    X[:,0],
    X[:,1],
    c=gmm_labels,
    s=30,
    cmap='viridis',
)

plt.scatter(
    gmm.means_[:,0],
    gmm.means_[:,1],
    label = 'centroids',
    c = 'red',
    marker='X',
    s=200,
)

plt.title("GMM Clustering")
plt.xlabel("Feature-1")
plt.ylabel("Feature-2")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()