def plot_pca_with_cancer_type(actual_tsv, predicted_tsv, cancer_tsv, save_path='figures/pca_plot_cancer_type.png'):
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from matplotlib.lines import Line2D

    # Load TSVs
    actual = pd.read_csv(actual_tsv, sep="\t", index_col=0)
    predicted = pd.read_csv(predicted_tsv, sep="\t", index_col=0)

    # Load cancer type table
    df = pd.read_csv(cancer_tsv, sep="\t")
    
    # Samples must appear in same order
    actual_samples = actual.columns.tolist()
    predicted_samples = predicted.columns.tolist()

    # Create mapping sample → cancer name
    cancer_map = dict(zip(df["sample"], df["_primary_disease"]))
    cancer_types = sorted(df["_primary_disease"].unique())

    cmap = plt.get_cmap("tab20")
    color_map = {ct: cmap(i % 20) for i, ct in enumerate(cancer_types)}

    # Colors for samples
    colors_actual = [color_map[cancer_map[s]] for s in actual_samples]
    colors_pred = [color_map[cancer_map[s]] for s in predicted_samples]

    # Prepare matrices
    A = actual.T.values      # shape: n_samples × 9000
    P = predicted.T.values   # shape: n_samples × 9000
    combined = np.vstack([A, P])

    # PCA
    pca = PCA(n_components=2, random_state=42)
    emb = pca.fit_transform(combined)

    A_emb = emb[:A.shape[0]]
    P_emb = emb[A.shape[0]:]

    # ---- Plot ----
    plt.figure(figsize=(11, 9))

    # Actual = circles
    plt.scatter(
        A_emb[:, 0], A_emb[:, 1],
        c=colors_actual,
        s=60,
        marker="o",
        edgecolor="black",
        linewidth=0.3,
        label="Actual"
    )

    # Predicted = squares
    plt.scatter(
        P_emb[:, 0], P_emb[:, 1],
        c=colors_pred,
        s=60,
        marker="s",
        linewidth=1.2,
        label="Predicted"
    )

    # Cancer type legend
    legend_elements = []
    for ct in cancer_types:
        legend_elements.append(
            Line2D([0], [0], marker='o', color='w',
                   markerfacecolor=color_map[ct], markersize=8, label=ct)
        )

    # Marker legend
    legend_elements.append(Line2D([0], [0], marker='o', color='black', markerfacecolor='gray', markersize=8, label="Actual"))
    legend_elements.append(Line2D([0], [0], marker='s', color='black', markersize=8, label="Predicted"))

    plt.legend(handles=legend_elements, bbox_to_anchor=(1.04, 1), loc="upper left")
    plt.title("PCA of Samples Colored by Cancer Type")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


# RUN
plot_pca_with_cancer_type(
    "outputs/actual.tsv",
    "outputs/predicted.tsv",
    "/home/mohsen/work/yorku/datasets/PANCAN/classification/cancer_type_common_samples_numeric.tsv"
)
