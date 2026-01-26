from typing import List, Tuple
import pandas as pd
import numpy as np

def compute_gene_tfidf(dataset_path: str, tfidf_path: str) -> pd.DataFrame:
    """
    Compute TF-IDF from a gene frequency table using paths from the loaded config.

    Parameters:
    ----------
    dataset_path : str
        Path to the input TSV file containing gene frequencies (genes as rows, samples as columns).
    tfidf_path : str
        Path to save the output TF-IDF matrix as a TSV file.
    Returns:
    -------
    pd.DataFrame
        TF-IDF DataFrame (genes x samples)
    """
    from sklearn.feature_extraction.text import TfidfTransformer

    df = pd.read_csv(dataset_path, sep="\t", index_col=0)

    assert (df.values >= 0).all(), "TF-IDF requires non-negative input values"

    transformer = TfidfTransformer(norm='l2', use_idf=True, smooth_idf=True)
    tfidf = transformer.fit_transform(df.values)

    tfidf_df = pd.DataFrame(tfidf.toarray(), index=df.index, columns=df.columns)
    tfidf_df= tfidf_df.round(4)
    tfidf_df.to_csv(tfidf_path, sep="\t")

    print(f"TF-IDF matrix saved to: {tfidf_path}")
    return tfidf_df


def compute_gene_zscore(dataset_path: str, zscore_path: str) -> pd.DataFrame:
    """
    Compute Z-score normalization for a gene × sample matrix using paths from the loaded config.

    Parameters:
    ----------
    dataset_path : str
        Path to the input TSV file containing gene frequencies (genes as rows, samples as columns).
    z_score_path : str
        Path to save the output Z-score normalized matrix as a TSV file.

    Returns:
    -------
    pd.DataFrame
        Z-score normalized DataFrame (genes x samples)
    """

    # Load input matrix (rows: genes, columns: samples)
    df = pd.read_csv(dataset_path, sep="\t", index_col=0)

    # Compute z-score normalization per gene (row)
    zscore_df = df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1), axis=0)
    zscore_df = zscore_df.round(4)
    # Save output
    zscore_df.to_csv(zscore_path, sep="\t")
    print(f"Z-score normalized matrix saved to: {zscore_path}")

    return zscore_df


def load_and_align_gene_expression_tensor(
    file_paths: List[str],
    fill_value: float = np.nan,
    union: bool = False,
) -> Tuple[np.ndarray, List[str], List[str]]:
    """
    Loads multiple gene expression TSV files and combines them into a 3D tensor,
    aligning genes and samples across files.

    Args:
        file_paths (List[str]): Paths to TSV files (rows: genes, columns: samples).
        fill_value (float): Value to fill in for missing genes/samples. Default is np.nan.
        union (bool): Whether to take the union (True) or intersection (False) of genes/samples.

    Returns:
        Tuple[np.ndarray, List[str], List[str]]:
            - Tensor of shape (num_genes, num_samples, num_files)
            - List of gene names (row labels)
            - List of sample names (column labels)
    """
    dfs = [pd.read_csv(path, sep='\t', index_col=0) for path in file_paths]
    dfs = [df.groupby(df.index).mean() for df in dfs]
    # Get combined gene and sample sets
    if union:
        all_genes = sorted(set.union(*(set(df.index) for df in dfs)))
        all_samples = sorted(set.union(*(set(df.columns) for df in dfs)))
    else:
        all_genes = sorted(set.intersection(*(set(df.index) for df in dfs)))
        all_samples = sorted(set.intersection(*(set(df.columns) for df in dfs)))

    aligned_matrices = []

    for df in dfs:
        aligned_df = df.reindex(index=all_genes, columns=all_samples, fill_value=fill_value)
        aligned_matrices.append(aligned_df.to_numpy())

    tensor = np.round(np.stack(aligned_matrices, axis=-1), 4)  # shape: (genes, samples, num_files)

    return tensor, all_genes, all_samples
