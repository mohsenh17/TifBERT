import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_distances

def plot_centroid_distance_heatmap(
    actual_tsv,
    predicted_tsv,
    cancer_tsv,
    save_path="figures/cancer_centroid_distance.pdf"
):
    # -------------------------
    # Load data
    # -------------------------
    actual = pd.read_csv(actual_tsv, sep="\t", index_col=0)
    predicted = pd.read_csv(predicted_tsv, sep="\t", index_col=0)
    cancer_df = pd.read_csv(cancer_tsv, sep="\t")

    samples = actual.columns.tolist()
    cancer_map = dict(zip(cancer_df["sample"], cancer_df["_primary_disease"]))
    cancer_types = sorted(cancer_df["_primary_disease"].unique())

    # -------------------------
    # Compute centroids
    # -------------------------
    actual_centroids = {}
    predicted_centroids = {}

    for ct in cancer_types:
        ct_samples = [s for s in samples if cancer_map[s] == ct]

        # Skip cancer types with no samples (should not happen)
        if len(ct_samples) == 0:
            continue

        A = actual[ct_samples].T.values
        P = predicted[ct_samples].T.values

        actual_centroids[ct] = A.mean(axis=0)
        predicted_centroids[ct] = P.mean(axis=0)

    # -------------------------
    # Compute cosine distance per cancer type
    # -------------------------
    distances = {}
    for ct in cancer_types:
        a = actual_centroids[ct].reshape(1, -1)
        p = predicted_centroids[ct].reshape(1, -1)
        d = cosine_distances(a, p)[0, 0]
        distances[ct] = d

    # Sort by distance (optional but looks great in a paper)
    sorted_items = sorted(distances.items(), key=lambda x: x[1], reverse=True)
    labels = [x[0] for x in sorted_items]
    values = np.array([x[1] for x in sorted_items]).reshape(-1, 1)

    # -------------------------
    # Plot heatmap (PDF quality)
    # -------------------------
    plt.figure(figsize=(3.2, 10))
    plt.style.use("seaborn-v0_8-white")

    ax = sns.heatmap(
        values,
        cmap="viridis",
        annot=True,
        fmt=".3f",
        yticklabels=labels,
        xticklabels=["Cosine Distance"],
        cbar=True
    )

    ax.set_title("Cancer-Type Centroid Distance\nActual vs Predicted", fontsize=14)

    plt.tight_layout()
    plt.savefig(save_path, format="pdf", dpi=600, bbox_inches="tight")
    plt.show()

    return distances


# ---- RUN ----
plot_centroid_distance_heatmap(
    "outputs/actual.tsv",
    "outputs/predicted.tsv",
    "/home/mohsen/work/yorku/datasets/PANCAN/classification/cancer_type_common_samples_numeric.tsv"
)
