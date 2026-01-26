import pandas as pd
import numpy as np

def compute_cancer_centroid_comparison(actual_tsv, predicted_tsv, cancer_tsv):
    """
    Computes per-cancer-type centroids for actual and predicted gene expression,
    and calculates distances and correlation between centroids.
    """
    # Load TSVs
    actual = pd.read_csv(actual_tsv, sep="\t", index_col=0)
    predicted = pd.read_csv(predicted_tsv, sep="\t", index_col=0)
    df = pd.read_csv(cancer_tsv, sep="\t")

    # Sample order
    actual_samples = actual.columns.tolist()
    predicted_samples = predicted.columns.tolist()

    # Mapping sample → cancer type
    cancer_map = dict(zip(df["sample"], df["_primary_disease"]))

    # Unique cancer types
    cancer_types = sorted(df["_primary_disease"].unique())

    # Compute centroids
    centroids_actual = {}
    centroids_pred = {}

    for ct in cancer_types:
        # Samples belonging to this cancer type
        ct_samples = [s for s in actual_samples if cancer_map[s] == ct]

        if not ct_samples:
            continue

        # Actual centroid
        A_vals = actual[ct_samples].T.values  # samples x genes
        centroids_actual[ct] = np.mean(A_vals, axis=0)

        # Predicted centroid
        P_vals = predicted[ct_samples].T.values
        centroids_pred[ct] = np.mean(P_vals, axis=0)

    # Compute Euclidean distance per cancer type
    centroid_distances = {ct: np.linalg.norm(centroids_actual[ct] - centroids_pred[ct])
                          for ct in centroids_actual.keys()}

    # Compute pairwise centroid distances and correlation
    ct_list = list(centroids_actual.keys())
    n = len(ct_list)
    D_actual = np.zeros((n, n))
    D_pred = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            D_actual[i, j] = np.linalg.norm(centroids_actual[ct_list[i]] - centroids_actual[ct_list[j]])
            D_pred[i, j] = np.linalg.norm(centroids_pred[ct_list[i]] - centroids_pred[ct_list[j]])

    # Flatten matrices and compute correlation
    actual_flat = D_actual[np.triu_indices(n, k=1)]
    pred_flat = D_pred[np.triu_indices(n, k=1)]
    correlation = np.corrcoef(actual_flat, pred_flat)[0,1]

    # Return results
    return {
        "centroid_distances": centroid_distances,  # per-cancer Euclidean distance
        "centroid_distance_correlation": correlation,
        "cancer_types": ct_list
    }


# Example usage
results = compute_cancer_centroid_comparison(
    "outputs/actual.tsv",
    "outputs/predicted.tsv",
    "/home/mohsen/work/yorku/datasets/PANCAN/classification/cancer_type_common_samples_numeric.tsv"
)

print("Per-cancer centroid distances (actual vs predicted):")
for ct, d in results["centroid_distances"].items():
    print(f"{ct}: {d:.3f}")

print(f"\nCentroid-distance correlation between actual and predicted: {results['centroid_distance_correlation']:.3f}")
