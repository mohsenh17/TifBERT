import pandas as pd
import numpy as np
import umap.umap_ as umap
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D

def plot_umap(actual_tsv, predicted_tsv, save_path='figures/umap_plot.png'):

    # Load TSVs
    actual = pd.read_csv(actual_tsv, sep="\t", index_col=0)
    predicted = pd.read_csv(predicted_tsv, sep="\t", index_col=0)

    # Columns = sample names; Rows = genes
    # transpose → samples as rows
    actual_T = actual.T
    predicted_T = predicted.T

    # Convert to numpy
    A = actual_T.values
    P = predicted_T.values

    # Fit UMAP on combined data
    combined = np.vstack([A, P])
    reducer = umap.UMAP(n_components=2, random_state=42)
    embedding = reducer.fit_transform(combined)

    # Split back
    A_emb = embedding[:A.shape[0]]
    P_emb = embedding[A.shape[0]:]

    # Plot
    plt.figure(figsize=(8, 6))
    plt.scatter(A_emb[:, 0], A_emb[:, 1], s=50, c="blue", label="Actual")
    plt.scatter(P_emb[:, 0], P_emb[:, 1], s=50, c="red", label="Predicted")
    plt.title("UMAP: Actual vs Predicted Samples")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()

"""plot_umap(
    "outputs/actual.tsv",
    "outputs/predicted.tsv"
)"""

def plot_umap_with_cancer_type(
    actual_tsv,
    predicted_tsv,
    cancer_tsv,
    save_path='figures/umap_plot_cancer_type.pdf'
):
    # -------------------------
    # Load data
    # -------------------------
    actual = pd.read_csv(actual_tsv, sep="\t", index_col=0)
    predicted = pd.read_csv(predicted_tsv, sep="\t", index_col=0)
    cancer_df = pd.read_csv(cancer_tsv, sep="\t")

    # Ensure sample orders match
    samples = actual.columns.tolist()
    cancer_map = dict(zip(cancer_df["sample"], cancer_df["_primary_disease"]))

    # List of cancer types
    cancer_types = sorted(cancer_df["_primary_disease"].unique())

    # -------------------------
    # Colors for cancer types
    # -------------------------
    palette = sns.color_palette("husl", len(cancer_types))
    color_map = {ct: palette[i] for i, ct in enumerate(cancer_types)}

    colors_actual = [color_map[cancer_map[s]] for s in samples]
    colors_pred   = [color_map[cancer_map[s]] for s in samples]

    # -------------------------
    # Prepare matrices
    # -------------------------
    A = actual.T.values
    P = predicted.T.values
    combined = np.vstack([A, P])

    # -------------------------
    # UMAP
    # -------------------------

    reducer = umap.UMAP(
        n_neighbors=30,
        min_dist=0.1,
        metric='euclidean',
        random_state=42
    )

    emb = reducer.fit_transform(combined)
    A_emb = emb[:A.shape[0]]
    P_emb = emb[A.shape[0]:]

    # -------------------------
    # Create figure with 2 stacked plots
    # -------------------------
    fig, axes = plt.subplots(2, 1, figsize=(10, 16))
    plt.style.use("seaborn-v0_8-whitegrid")

    # -----------------------------------------
    # TOP: Actual
    # -----------------------------------------
    ax = axes[0]
    ax.scatter(
        A_emb[:, 0], A_emb[:, 1],
        c=colors_actual,
        s=45,
        marker="o",
        alpha=0.85,
        linewidths=0.4,
        edgecolor="black"
    )
    ax.set_title("UMAP Projection – Actual", fontsize=16)

    # -----------------------------------------
    # BOTTOM: Predicted
    # -----------------------------------------
    ax = axes[1]
    ax.scatter(
        P_emb[:, 0], P_emb[:, 1],
        c=colors_pred,
        s=45,
        marker="s",
        alpha=0.85,
        linewidths=0.4,
        edgecolor="black"
    )
    ax.set_title("UMAP Projection – Predicted", fontsize=16)

    # -----------------------------------------
    # Legends placed on the right
    # -----------------------------------------
    cancer_legend = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=color_map[ct], markersize=8, label=ct)
        for ct in cancer_types
    ]

    marker_legend = [
        Line2D([0], [0], marker='o', color='black', markersize=8, label='Actual'),
        Line2D([0], [0], marker='s', color='black', markersize=8, label='Predicted'),
    ]

    fig.legend(handles=cancer_legend,
               title="Cancer Types",
               bbox_to_anchor=(1.02, 0.5),
               loc="center left")

    fig.legend(handles=marker_legend,
               bbox_to_anchor=(1.02, 1.0),
               loc="upper left")

    plt.tight_layout()

    # -------------------------
    # Save PDF
    # -------------------------
    fig.savefig(save_path, format="pdf", dpi=600, bbox_inches="tight")
    plt.show()

plot_umap_with_cancer_type(
    "outputs/actual.tsv",
    "outputs/predicted.tsv",
    "/home/mohsen/work/yorku/datasets/PANCAN/classification/cancer_type_common_samples_numeric.tsv"
)