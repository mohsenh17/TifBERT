import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_cancer_type_correlation(actual_tsv, predicted_tsv, cancer_tsv, save_path='figures/cancer_type_corr.png'):
    """
    Computes cancer-type centroids, calculates correlation matrices (actual vs predicted),
    and plots side-by-side heatmaps for visual comparison.
    """
    # Load TSVs
    actual = pd.read_csv(actual_tsv, sep="\t", index_col=0)
    predicted = pd.read_csv(predicted_tsv, sep="\t", index_col=0)
    df = pd.read_csv(cancer_tsv, sep="\t")
    
    # Map sample -> cancer type
    cancer_map = dict(zip(df["sample"], df["_primary_disease"]))
    cancer_types = sorted(df["_primary_disease"].unique())
    
    # Compute centroids per cancer type
    centroids_actual = {}
    centroids_pred = {}
    
    for ct in cancer_types:
        ct_samples = [s for s in actual.columns if cancer_map[s] == ct]
        if not ct_samples:
            continue
        centroids_actual[ct] = actual[ct_samples].mean(axis=1)
        centroids_pred[ct] = predicted[ct_samples].mean(axis=1)
    
    # Convert to DataFrames: genes x cancer types
    df_actual = pd.DataFrame(centroids_actual)
    df_pred = pd.DataFrame(centroids_pred)
    
    # Compute correlation matrices (cancer_type x cancer_type)
    corr_actual = df_actual.corr()
    corr_pred = df_pred.corr()
    
    # Plot heatmaps side by side
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    sns.heatmap(corr_actual, ax=axes[0], cmap='vlag', vmin=-1, vmax=1,
                cbar_kws={'label': 'Pearson r'}, square=True, annot=False)
    axes[0].set_title('Actual Cancer-Type Correlation')
    
    sns.heatmap(corr_pred, ax=axes[1], cmap='vlag', vmin=-1, vmax=1,
                cbar_kws={'label': 'Pearson r'}, square=True, annot=False)
    axes[1].set_title('Predicted Cancer-Type Correlation')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    
    return corr_actual, corr_pred

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

def plot_cancer_type_cosine_similarity(actual_tsv, predicted_tsv, cancer_tsv, save_path='figures/cancer_type_cosine.png'):
    """
    Computes cancer-type centroids, calculates cosine similarity matrices (actual vs predicted),
    and plots side-by-side heatmaps for visual comparison.
    """
    # Load TSVs
    actual = pd.read_csv(actual_tsv, sep="\t", index_col=0)
    predicted = pd.read_csv(predicted_tsv, sep="\t", index_col=0)
    df = pd.read_csv(cancer_tsv, sep="\t")
    
    # Map sample -> cancer type
    cancer_map = dict(zip(df["sample"], df["_primary_disease"]))
    cancer_types = sorted(df["_primary_disease"].unique())
    
    # Compute centroids per cancer type
    centroids_actual = []
    centroids_pred = []
    valid_cancer_types = []

    for ct in cancer_types:
        ct_samples = [s for s in actual.columns if cancer_map[s] == ct]
        if not ct_samples:
            continue
        centroids_actual.append(actual[ct_samples].mean(axis=1).values)
        centroids_pred.append(predicted[ct_samples].mean(axis=1).values)
        valid_cancer_types.append(ct)

    # Convert to numpy arrays: cancer_types x genes
    X_actual = np.vstack(centroids_actual)
    X_pred = np.vstack(centroids_pred)

    # Compute cosine similarity matrices
    cos_sim_actual = cosine_similarity(X_actual)
    cos_sim_pred = cosine_similarity(X_pred)
    
    # Plot heatmaps side by side
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    sns.heatmap(cos_sim_actual, ax=axes[0], cmap='vlag', vmin=0, vmax=1,
                cbar_kws={'label': 'Cosine similarity'}, square=True, xticklabels=valid_cancer_types, yticklabels=valid_cancer_types)
    axes[0].set_title('Actual Cancer-Type Cosine Similarity')
    
    sns.heatmap(cos_sim_pred, ax=axes[1], cmap='vlag', vmin=0, vmax=1,
                cbar_kws={'label': 'Cosine similarity'}, square=True, xticklabels=valid_cancer_types, yticklabels=valid_cancer_types)
    axes[1].set_title('Predicted Cancer-Type Cosine Similarity')
    
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    
    return cos_sim_actual, cos_sim_pred
cos_actual, cos_pred = plot_cancer_type_cosine_similarity(
    "outputs/actual.tsv",
    "outputs/predicted.tsv",
    "/home/mohsen/work/yorku/datasets/PANCAN/classification/cancer_type_common_samples_numeric.tsv"
)

"""
corr_actual, corr_pred = plot_cancer_type_correlation(
    "outputs/actual.tsv",
    "outputs/predicted.tsv",
    "/home/mohsen/work/yorku/datasets/PANCAN/classification/cancer_type_common_samples_numeric.tsv"
)
"""