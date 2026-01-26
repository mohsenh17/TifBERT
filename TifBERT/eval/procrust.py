import pandas as pd
import numpy as np
from scipy.spatial import procrustes

def procrustes_centroid_comparison(actual_tsv, predicted_tsv, cancer_tsv):
    """
    Computes per-cancer-type centroids for actual and predicted samples,
    performs Procrustes alignment, and returns the disparity.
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
    centroids_actual = []
    centroids_pred = []
    valid_cancer_types = []

    for ct in cancer_types:
        ct_samples = [s for s in actual_samples if cancer_map[s] == ct]
        if not ct_samples:
            continue

        A_vals = actual[ct_samples].T.values  # samples x genes
        P_vals = predicted[ct_samples].T.values

        centroids_actual.append(np.mean(A_vals, axis=0))
        centroids_pred.append(np.mean(P_vals, axis=0))
        valid_cancer_types.append(ct)

    # Convert to numpy arrays (cancer_types x genes)
    X_actual = np.vstack(centroids_actual)
    X_pred = np.vstack(centroids_pred)

    # Perform Procrustes analysis
    mtx1, mtx2, disparity = procrustes(X_actual, X_pred)

    print(f"Procrustes disparity (lower = more similar shape): {disparity:.4f}")

    return {
        "disparity": disparity,
        "cancer_types": valid_cancer_types,
        "aligned_actual": mtx1,
        "aligned_predicted": mtx2
    }


# Example usage
"""results = procrustes_centroid_comparison(
    "outputs/actual.tsv",
    "outputs/predicted.tsv",
    "/home/mohsen/work/yorku/datasets/PANCAN/classification/cancer_type_common_samples_numeric.tsv"
)"""

import pandas as pd
import numpy as np
from scipy.spatial import procrustes
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def plot_procrustes_centroids(actual_tsv, predicted_tsv, cancer_tsv, save_path='figures/procrustes_centroids.png'):
    # Load data
    actual = pd.read_csv(actual_tsv, sep="\t", index_col=0)
    predicted = pd.read_csv(predicted_tsv, sep="\t", index_col=0)
    df = pd.read_csv(cancer_tsv, sep="\t")

    # Sample order
    actual_samples = actual.columns.tolist()
    predicted_samples = predicted.columns.tolist()

    # Mapping sample → cancer type
    cancer_map = dict(zip(df["sample"], df["_primary_disease"]))
    cancer_types = sorted(df["_primary_disease"].unique())
    cmap = plt.get_cmap("tab20")
    color_map = {ct: cmap(i % 20) for i, ct in enumerate(cancer_types)}

    # Compute centroids
    centroids_actual = []
    centroids_pred = []
    valid_cancer_types = []

    for ct in cancer_types:
        ct_samples = [s for s in actual_samples if cancer_map[s] == ct]
        if not ct_samples:
            continue

        A_vals = actual[ct_samples].T.values
        P_vals = predicted[ct_samples].T.values

        centroids_actual.append(np.mean(A_vals, axis=0))
        centroids_pred.append(np.mean(P_vals, axis=0))
        valid_cancer_types.append(ct)

    # Convert to numpy arrays
    X_actual = np.vstack(centroids_actual)
    X_pred = np.vstack(centroids_pred)

    # Procrustes alignment
    mtx1, mtx2, disparity = procrustes(X_actual, X_pred)
    print(f"Procrustes disparity: {disparity:.4f}")

    # Reduce to 2D for visualization
    pca = PCA(n_components=2, random_state=42)
    combined = np.vstack([mtx1, mtx2])
    pca_2d = pca.fit_transform(combined)
    A_2d = pca_2d[:len(mtx1)]
    P_2d = pca_2d[len(mtx1):]

    # Plot
    plt.figure(figsize=(10, 8))
    for i, ct in enumerate(valid_cancer_types):
        plt.scatter(A_2d[i, 0], A_2d[i, 1],
                    color=color_map[ct],
                    s=120, marker='o', edgecolor='black', label=ct if i==0 else "")
        plt.scatter(P_2d[i, 0], P_2d[i, 1],
                    color=color_map[ct],
                    s=120, marker='s', edgecolor='black')

        # Connect actual → predicted with a line
        plt.plot([A_2d[i, 0], P_2d[i, 0]], [A_2d[i, 1], P_2d[i, 1]],
                 color='gray', linestyle='--', linewidth=1)

    # Legend for cancer types
    legend_elements = [Line2D([0], [0], marker='o', color='w',
                              markerfacecolor=color_map[ct], markersize=10,
                              label=ct) for ct in valid_cancer_types]

    # Add markers legend
    legend_elements.append(Line2D([0], [0], marker='o', color='black', markersize=10, label='Actual', markerfacecolor='white'))
    legend_elements.append(Line2D([0], [0], marker='s', color='black', markersize=10, label='Predicted', markerfacecolor='white'))

    plt.legend(handles=legend_elements, bbox_to_anchor=(1.04, 1), loc="upper left")
    plt.title("Procrustes-Aligned Cancer-Type Centroids (Actual vs Predicted)")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
"""
plot_procrustes_centroids(
    "outputs/actual.tsv",
    "outputs/predicted.tsv",
    "/home/mohsen/work/yorku/datasets/PANCAN/classification/cancer_type_common_samples_numeric.tsv"
)
"""


import pandas as pd
import numpy as np
from scipy.spatial import procrustes
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib as mpl

def plot_procrustes_centroids(
    actual_tsv, predicted_tsv, cancer_tsv,
    save_path="figures/procrustes_centroids.pdf"
):
    import pandas as pd
    import numpy as np
    from scipy.spatial import procrustes
    from sklearn.decomposition import PCA
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    from matplotlib.lines import Line2D
    import seaborn as sns

    # Publication style
    mpl.rcParams.update({
        "font.size": 12,
        "figure.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42
    })

    actual = pd.read_csv(actual_tsv, sep="\t", index_col=0)
    predicted = pd.read_csv(predicted_tsv, sep="\t", index_col=0)
    df = pd.read_csv(cancer_tsv, sep="\t")

    actual_samples = actual.columns.tolist()
    cancer_map = dict(zip(df["sample"], df["_primary_disease"]))
    cancer_types = sorted(df["_primary_disease"].unique())

    # Color palette
    palette = sns.color_palette("husl", len(cancer_types))

    color_map = dict(zip(cancer_types, palette))
    #color_map = {ct: palette(i) for i, ct in enumerate(cancer_types)}

    # Compute centroids
    centroids_actual = []
    centroids_pred = []
    valid_cancer_types = []

    for ct in cancer_types:
        ct_samples = [s for s in actual_samples if cancer_map[s] == ct]
        if not ct_samples:
            continue

        A_vals = actual[ct_samples].T.values
        P_vals = predicted[ct_samples].T.values

        centroids_actual.append(A_vals.mean(axis=0))
        centroids_pred.append(P_vals.mean(axis=0))
        valid_cancer_types.append(ct)

    centroids_actual = np.vstack(centroids_actual)
    centroids_pred = np.vstack(centroids_pred)

    # Procrustes
    mtx1, mtx2, disparity = procrustes(centroids_actual, centroids_pred)
    print(f"Procrustes disparity: {disparity:.4f}")

    # PCA for visualization
    combined = np.vstack([mtx1, mtx2])
    A_2d, P_2d = np.split(PCA(n_components=2).fit_transform(combined), 2)

    # --- FIXED LAYOUT ---
    fig = plt.figure(figsize=(10, 8), constrained_layout=True)
    ax = fig.add_subplot(111)

    # Plot centroids and connecting lines
    for i, ct in enumerate(valid_cancer_types):
        c = color_map[ct]

        ax.scatter(A_2d[i, 0], A_2d[i, 1], color=c,
                   s=110, marker="o", edgecolor="black", linewidth=0.7)

        ax.scatter(P_2d[i, 0], P_2d[i, 1], color=c,
                   s=110, marker="s", edgecolor="black", linewidth=0.7)

        ax.plot(
            [A_2d[i, 0], P_2d[i, 0]],
            [A_2d[i, 1], P_2d[i, 1]],
            color=c, alpha=0.45, linewidth=1.2
        )

    # Marker legend (actual vs predicted)
    marker_legend_handles = [
        Line2D([0], [0], marker="o", color="black", markersize=9,
               label="Actual centroids", markerfacecolor="black"),
        Line2D([0], [0], marker="s", color="black", markersize=9,
               label="Predicted centroids", markerfacecolor="black")
    ]

    lgd1 = ax.legend(
        handles=marker_legend_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0)
    )

    # Color legend (cancer types)
    cancer_legend_handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=color_map[ct], markeredgecolor="black",
               markersize=8, label=ct)
        for ct in valid_cancer_types
    ]

    lgd2 = plt.legend(
        handles=cancer_legend_handles,
        title="Cancer Types",
        loc="center left",
        bbox_to_anchor=(1.01, 0.4),
        ncol=1,
        fontsize=9
    )

    ax.add_artist(lgd1)

    ax.set_title("Procrustes-Aligned Cancer-Type Centroid Shifts")
    ax.set_xlabel("PCA Component 1")
    ax.set_ylabel("PCA Component 2")

    # IMPORTANT FIX:
    # No tight_layout(), no bbox_inches="tight"
    fig.savefig(save_path, format="pdf")
    plt.close(fig)
    return centroids_actual, centroids_pred, cancer_types


def plot_centroid_shift_magnitudes(centroids_actual, centroids_pred, cancer_types, save="figures/shift_magnitude.pdf"):
    shifts = np.linalg.norm(centroids_actual - centroids_pred, axis=1)

    plt.figure(figsize=(10, 5))
    plt.bar(cancer_types, shifts)
    plt.xticks(rotation=90)
    plt.ylabel("Centroid Shift Magnitude")
    plt.title("Prediction Deviation per Cancer Type")
    plt.tight_layout()
    plt.savefig(save, format="pdf")
    plt.close()
from sklearn.metrics.pairwise import cosine_similarity

def plot_centroid_cosine_similarity(centroids_actual, centroids_pred, cancer_types, save="figures/centroid_cosine.pdf"):
    cos = np.diag(cosine_similarity(centroids_actual, centroids_pred))

    plt.figure(figsize=(10, 5))
    plt.bar(cancer_types, cos)
    plt.xticks(rotation=90)
    plt.ylabel("Cosine Similarity")
    plt.title("Centroid Direction Similarity (Actual vs Predicted)")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(save, format="pdf")
    plt.close()

centroids_actual, centroids_pred, cancer_types = plot_procrustes_centroids(
    "outputs/actual.tsv",
    "outputs/predicted.tsv",
    "/home/mohsen/work/yorku/datasets/PANCAN/classification/cancer_type_common_samples_numeric.tsv"
)

plot_centroid_shift_magnitudes(centroids_actual, centroids_pred, cancer_types)
plot_centroid_cosine_similarity(centroids_actual, centroids_pred, cancer_types)



def plot_procrustes_centroids_tissue(
    actual_tsv, predicted_tsv, tissue_tsv,
    save_path="figures/GTEx_procrustes_centroids_tissue.pdf"
):
    import pandas as pd
    import numpy as np
    from scipy.spatial import procrustes
    from sklearn.decomposition import PCA
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    from matplotlib.lines import Line2D
    import seaborn as sns

    # Publication style
    mpl.rcParams.update({
        "font.size": 12,
        "figure.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42
    })

    actual = pd.read_csv(actual_tsv, sep="\t", index_col=0)
    predicted = pd.read_csv(predicted_tsv, sep="\t", index_col=0)
    tissue_df = pd.read_csv(tissue_tsv, sep="\t")

    samples = actual.columns.tolist()
    predicted = predicted[samples]

    tissue_map = dict(zip(tissue_df["SAMPID"], tissue_df["SMTS"]))

    # Keep only samples with tissue annotation
    valid_samples = [s for s in samples if s in tissue_map]
    actual = actual[valid_samples]
    predicted = predicted[valid_samples]
    samples = valid_samples

    tissues = sorted(pd.unique([tissue_map[s] for s in samples]))

    # Color palette
    cmap = plt.get_cmap("tab20b", len(tissues))
    palette = sns.color_palette("husl", len(tissues))
    color_map = {t: palette(i) for i, t in enumerate(tissues)}

    centroids_actual = []
    centroids_pred = []
    valid_tissues = []

    for t in tissues:
        t_samples = [s for s in samples if tissue_map[s] == t]
        if not t_samples:
            continue

        A_vals = actual[t_samples].T.values
        P_vals = predicted[t_samples].T.values

        centroids_actual.append(A_vals.mean(axis=0))
        centroids_pred.append(P_vals.mean(axis=0))
        valid_tissues.append(t)

    centroids_actual = np.vstack(centroids_actual)
    centroids_pred = np.vstack(centroids_pred)

    mtx1, mtx2, disparity = procrustes(centroids_actual, centroids_pred)
    print(f"Procrustes disparity (tissue): {disparity:.4f}")

    combined = np.vstack([mtx1, mtx2])
    A_2d, P_2d = np.split(PCA(n_components=2).fit_transform(combined), 2)

    fig = plt.figure(figsize=(10, 8), constrained_layout=True)
    ax = fig.add_subplot(111)

    for i, t in enumerate(valid_tissues):
        c = color_map[t]

        ax.scatter(A_2d[i, 0], A_2d[i, 1], color=c,
                   s=110, marker="o", edgecolor="black", linewidth=0.7)

        ax.scatter(P_2d[i, 0], P_2d[i, 1], color=c,
                   s=110, marker="s", edgecolor="black", linewidth=0.7)

        ax.plot(
            [A_2d[i, 0], P_2d[i, 0]],
            [A_2d[i, 1], P_2d[i, 1]],
            color=c, alpha=0.45, linewidth=1.2
        )

    marker_legend_handles = [
        Line2D([0], [0], marker="o", color="black", markersize=9,
               label="Actual centroids", markerfacecolor="black"),
        Line2D([0], [0], marker="s", color="black", markersize=9,
               label="Predicted centroids", markerfacecolor="black")
    ]

    lgd1 = ax.legend(
        handles=marker_legend_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0)
    )

    tissue_legend_handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=color_map[t], markeredgecolor="black",
               markersize=8, label=t)
        for t in valid_tissues
    ]

    lgd2 = plt.legend(
        handles=tissue_legend_handles,
        title="Tissue (SMTS)",
        loc="center left",
        bbox_to_anchor=(1.01, 0.4),
        ncol=1,
        fontsize=9
    )

    ax.add_artist(lgd1)

    ax.set_title("Procrustes-Aligned Tissue Centroid Shifts")
    ax.set_xlabel("PCA Component 1")
    ax.set_ylabel("PCA Component 2")

    fig.savefig(save_path, format="pdf")
    plt.close(fig)

    return centroids_actual, centroids_pred, valid_tissues

"""plot_procrustes_centroids_tissue(
    "GTEx_outputs/actual.tsv",
    "GTEx_outputs/predicted.tsv",
    "/home/mohsen/work/yorku/datasets/GTEx/GTEx_Analysis_v10_Annotations_SampleTissueDS.txt"
)"""
