import pandas as pd
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def plot_tsne_with_cancer_and_perm(predicted_tsv, cancer_tsv, save_path='figures/tsne_plot_cancer_type_permuted.png'):

    # Load predicted table
    predicted = pd.read_csv(predicted_tsv, sep="\t", index_col=0)

    # Load cancer type annotations
    df = pd.read_csv(cancer_tsv, sep="\t")

    # Map sample -> cancer type
    cancer_map = dict(zip(df["sample"], df["_primary_disease"]))
    cancer_types = sorted(df["_primary_disease"].unique())

    # Define colors for cancer types
    cmap = plt.get_cmap("tab20")
    color_map = {ct: cmap(i % 20) for i, ct in enumerate(cancer_types)}

    # Map suffix to marker
    marker_map = {
        "_orig": "d",
        "_perm1": "s",
        "_perm2": "D",
        "_perm3": "^",
        "_perm4": "8",
        "_perm5": "P",
        "_perm6": "*",
    }

    # Prepare data
    samples = predicted.columns.tolist()
    X = predicted.T.values
    sample_colors = []
    sample_markers = []

    for s in samples:
        # Extract base sample name (before _perm / _orig)
        base_name = s
        suffix = "_orig"  # default
        for key in marker_map.keys():
            if s.endswith(key):
                suffix = key
                base_name = s[:-len(key)]
                break

        # Get cancer type from base name
        ct = cancer_map.get(base_name, "Unknown")
        sample_colors.append(color_map.get(ct, "gray"))
        sample_markers.append(marker_map[suffix])

    # t-SNE
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init="pca",
        random_state=42
    )
    X_emb = tsne.fit_transform(X)

    # ---- Plot ----
    plt.figure(figsize=(11, 9))

    # Plot each point individually with marker and color
    for xi, yi, c, m in zip(X_emb[:,0], X_emb[:,1], sample_colors, sample_markers):
        plt.scatter(xi, yi, c=[c], marker=m, s=60, edgecolor="black", linewidth=0.4)

    # Build legend for cancer types
    legend_cancer = [Line2D([0],[0], marker='o', color='w', markerfacecolor=color_map[ct],
                             markersize=8, label=ct) for ct in cancer_types]

    # Build legend for permutation type
    legend_perm = [Line2D([0],[0], marker=marker_map[k], color='black', linestyle='',
                          markersize=8, label=k.replace("_","")) for k in marker_map.keys()]

    plt.legend(handles=legend_cancer + legend_perm, bbox_to_anchor=(1.04,1), loc="upper left")
    plt.title("t-SNE of Predicted Samples by Cancer Type & Permutation Type")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


# Example call
plot_tsne_with_cancer_and_perm(
    "outputs/predicted_permuted_6.tsv",
    "/home/mohsen/work/yorku/datasets/PANCAN/classification/cancer_type_common_samples_numeric.tsv"
)
