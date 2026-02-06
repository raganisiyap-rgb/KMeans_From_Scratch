
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

def initialize_centroids(X, k, random_state=42):
    np.random.seed(random_state)
    indices = np.random.choice(len(X), k, replace=False)
    return X[indices]

def assign_clusters(X, centroids):
    distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
    return np.argmin(distances, axis=1)

def update_centroids(X, labels, k):
    return np.array([X[labels == i].mean(axis=0) for i in range(k)])

def has_converged(old_centroids, new_centroids, tol=1e-4):
    return np.all(np.linalg.norm(old_centroids - new_centroids, axis=1) < tol)

def kmeans(X, k, max_iters=300):
    centroids = initialize_centroids(X, k)
    for _ in range(max_iters):
        labels = assign_clusters(X, centroids)
        new_centroids = update_centroids(X, labels, k)
        if has_converged(centroids, new_centroids):
            break
        centroids = new_centroids
    return labels, centroids

def main():
    X, _ = make_blobs(n_samples=600, centers=3, cluster_std=1.6, random_state=42)

    results = {}
    for k in range(2, 9):
        labels, _ = kmeans(X, k)
        score = silhouette_score(X, labels)
        results[k] = score
        print(f"k={k}, Silhouette Score={score:.4f}")

    best_k = max(results, key=results.get)
    print("\nBest k:", best_k)

if __name__ == "__main__":
    main()
