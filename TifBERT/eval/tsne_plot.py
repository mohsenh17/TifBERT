import pandas as pd
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

def plot_tsne_with_cancer_type(actual_tsv, predicted_tsv, cancer_tsv, save_path='figures/tsne_plot_cancer_type.png'):

    # Load TSVs
    actual = pd.read_csv(actual_tsv, sep="\t", index_col=0)
    predicted = pd.read_csv(predicted_tsv, sep="\t", index_col=0)

    # Load cancer type table
    df = pd.read_csv(cancer_tsv, sep="\t")
    
    # Samples must appear in same order
    actual_samples = actual.columns.tolist()
    predicted_samples = predicted.columns.tolist()

    # Create mapping sample → cancer numeric
    cancer_map = dict(zip(df["sample"], df["_primary_disease"]))
    cancer_types = sorted(df["_primary_disease"].unique())
    cmap = plt.get_cmap("tab20")
    color_map = {ct: cmap(i % 20) for i, ct in enumerate(cancer_types)}

    # Build color arrays for actual/predicted
    colors_actual = [color_map[cancer_map[s]] for s in actual_samples]
    colors_pred = [color_map[cancer_map[s]] for s in predicted_samples]

    # Prepare matrices
    A = actual.T.values
    P = predicted.T.values
    combined = np.vstack([A, P])

    # t-SNE
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate='auto',
        init='pca',
        random_state=42
    )
    emb = tsne.fit_transform(combined)

    A_emb = emb[:A.shape[0]]
    P_emb = emb[A.shape[0]:]

    # ---- Plot ----
    plt.figure(figsize=(11, 9))

    # Actual
    plt.scatter(
        A_emb[:, 0], A_emb[:, 1],
        c=colors_actual,
        s=60,
        marker="o",
        edgecolor="black",
        linewidth=0.3,
        label="Actual"
    )

    # Predicted
    plt.scatter(
        P_emb[:, 0], P_emb[:, 1],
        c=colors_pred,
        s=60,
        marker="s",
        linewidth=1.2,
        label="Predicted"
    )

    # Build cancer type legend
    from matplotlib.lines import Line2D
    legend_elements = []

    for ct in cancer_types:
        legend_elements.append(
            Line2D([0], [0], marker='o', color='w',
                   markerfacecolor=color_map[ct], markersize=8,
                   label=ct)
        )

    # Add marker-type legend
    legend_elements.append(
        Line2D([0], [0], marker='o', color='black',
               markerfacecolor='grey', markersize=8, label="Actual")
    )
    legend_elements.append(
        Line2D([0], [0], marker='s', color='black',
               markersize=8, label="Predicted")
    )

    plt.legend(handles=legend_elements, bbox_to_anchor=(1.04, 1), loc="upper left")
    plt.title("t-SNE of Samples Colored by Cancer Type")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
import pandas as pd
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns

def plot_tsne_with_cancer_type(
    actual_tsv,
    predicted_tsv,
    cancer_tsv,
    save_path='figures/tsne_plot_cancer_type.pdf'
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

    # Categorical list (33 cancer types)
    cancer_types = sorted(cancer_df["_primary_disease"].unique())

    # -------------------------
    # High-quality colormap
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
    # t-SNE
    # -------------------------
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate='auto',
        init='pca',
        random_state=42,
    )

    emb = tsne.fit_transform(combined)
    A_emb = emb[:A.shape[0]]
    P_emb = emb[A.shape[0]:]

    # -------------------------
    # Create figure with 2 subplots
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
    ax.set_title("t-SNE Projection – Actual", fontsize=16)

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
    ax.set_title("t-SNE Projection – Predicted", fontsize=16)

    # -----------------------------------------
    # Shared legends on right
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

    # Save high-quality PDF
    fig.savefig(save_path, format="pdf", dpi=600, bbox_inches="tight")
    plt.show()


"""plot_tsne_with_cancer_type(
    "outputs/actual.tsv",
    "outputs/predicted.tsv",
    "/home/mohsen/work/yorku/datasets/PANCAN/classification/cancer_type_common_samples_numeric.tsv"
)"""

plot_tsne_with_cancer_type(
    "outputs/actual.tsv",
    "outputs/predicted.tsv",
    "/home/mohsen/work/yorku/datasets/PANCAN/classification/cancer_type_common_samples_numeric.tsv"
)