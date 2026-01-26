from typing import List, Dict, Optional, Set, Tuple
from bulkGeneFormer.config.load_config import load_config
from pathlib import Path
import os

import pandas as pd
import numpy as np


def clean_expression_matrix(
    input_path: str,
    clean_output_path: str,
    gene_qc_params: dict
):
    """
    Cleans an expression matrix by:
    1. Dropping rows with NA values
    2. Filtering low-expression and low-variance genes

    Args:
        input_path (str): Path to the original expression matrix (.tsv)
        clean_output_path (str): Path to save the final cleaned matrix
        gene_qc_params (dict): Dictionary with:
            - 'min_median_expr' (float): min acceptable gene median expression
            - 'min_variance_quantile' (float): quantile cutoff for gene variance

    Returns:
        pd.DataFrame: Cleaned expression matrix
    """
    # Step 1: Load and drop NA rows
    df = pd.read_csv(input_path, sep='\t')
    print(f"Original shape: {df.shape}")
    df = df.dropna()
    print(f"After dropna: {df.shape}")
 
    # Step 2: Set gene IDs as index
    expr_df = df.set_index(df.columns[0])
    print(f"Expression matrix shape: {expr_df.shape}")
    
    # Step 3: Compute gene-level stats
    gene_medians = expr_df.median(axis=1)
    gene_vars = expr_df.var(axis=1)

    # Step 4: Identify low-quality genes
    low_expr_genes = gene_medians[gene_medians < gene_qc_params['min_median_expr']].index
    low_var_genes = gene_vars[gene_vars < gene_vars.quantile(gene_qc_params['min_variance_quantile'])].index
    genes_to_remove = low_expr_genes.union(low_var_genes)
    
    print(f"Removing {len(genes_to_remove)} low-quality genes")

    # Step 5: Filter and save
    clean_expr_df = expr_df.drop(index=genes_to_remove)
    print(f"Cleaned expression matrix shape: {clean_expr_df.shape}")
    clean_expr_df.to_csv(clean_output_path, sep='\t')

    return clean_expr_df



def replace_ids_with_gene_symbols(
    dataset_path: str,
    mapping_path: str,
    output_path: str,
) -> None:
    """
    Replace Ensembl gene IDs in a data file with gene symbols using a mapping file.

    Parameters:
    ----------
    data_path : str
        Path to the input TSV file containing a 'sample' column with Ensembl gene IDs.
    mapping_path : str
        Path to the TSV file containing at least two columns:
        - 'id': Ensembl gene IDs (e.g., ENSG00000123456 or ENSG00000123456.14)
        - 'gene': Corresponding gene symbols (e.g., TP53)
    output_path : str
        Path to save the updated TSV file with Ensembl IDs replaced by gene symbols.

    Returns:
    -------
    None
        The updated file is saved to `output_path`. No object is returned.
    """

    mapping_df = pd.read_csv(mapping_path, sep="\t")
    dataset_df = pd.read_csv(dataset_path, sep="\t")


    merged_df = dataset_df.merge(mapping_df, left_on='sample', right_on='id', how='left')
    merged_df['sample'] = merged_df['gene']

    merged_df = merged_df.drop(columns=['id', 'gene', 'chrom', 'chromStart', 
                                        'chromEnd', 'strand'])


    merged_df.to_csv(output_path, sep="\t", index=False)
    print(f"File saved: {output_path}")



def intersect_genes_and_samples_across_tsvs(
    datasets_paths: List[str],
    output_dir: str,
) -> dict:
    """
    Finds the intersection of gene names (rows) and sample names (columns)
    across multiple TSV files and saves filtered versions.

    Args:
        datasets_paths (List[str]): List of TSV file paths (genes as row index, samples as columns)
        output_dir (Optional[str]): Directory to save filtered versions (if save_filtered=True)
        

    Returns:
        dict: {
            'common_genes': List[str],
            'common_samples': List[str] 
        }
    """
    gene_sets = []
    sample_sets = []

    for dataset_path in datasets_paths:
        df = pd.read_csv(dataset_path, sep='\t', index_col=0)
        gene_sets.append(set(df.index))
        sample_sets.append(set(df.columns))

    common_genes = sorted(set.intersection(*gene_sets))
    common_samples = sorted(set.intersection(*sample_sets))

    print(f"Common genes: {len(common_genes)}")
    print(f"Common samples: {len(common_samples)}")

    for dataset_path in datasets_paths:
        df = pd.read_csv(dataset_path, sep='\t', index_col=0)
        filtered_df = df.loc[df.index.intersection(common_genes)]
        filtered_df = filtered_df.loc[:, filtered_df.columns.intersection(common_samples)]
        output_path = output_dir / Path(dataset_path).with_suffix('').name
        filtered_df.to_csv(f"{output_path}_common.tsv", sep='\t')
        print(f"Saved filtered: {output_path}_common.tsv")

    return {
        'common_genes': common_genes,
        'common_samples': common_samples
    }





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



def create_gene_passages(tfidf_path: str, expression_path: str,
                         gene_passage_path: str,
                         expression_threshold: float = None) -> list:
    """
    Creates gene passages for each sample by sorting genes based on their TF-IDF values. Optionaly, only includes genes with exp > expression_threshold for that sample.

    Each passage starts with the sample name, followed by a colon, and then the gene names
    sorted in descending order of TF-IDF values for that sample.

    Parameters:
    -----------
    tfidf_path : str
        Path to the TF-IDF TSV file. It should have the same structure as the expression file:
        genes in the first column, samples in the first row.

    output_path : str
        Saves the generated passages to the specified text file.
    
    expression_threshold : float, optional
        If provided, only genes with exp values above this threshold will be included in the

    Returns:
    --------
    None
    """
    # Load the datasets
    tfidf_df = pd.read_csv(tfidf_path, sep="\t", index_col=0)
    expr_df = pd.read_csv(expression_path, sep="\t", index_col=0)

    tfidf_df = tfidf_df.groupby(tfidf_df.index).mean()
    expr_df = expr_df.groupby(expr_df.index).mean()

    tfidf_df = tfidf_df.T
    expr_df = expr_df.T

    passages = []

    for sample in tfidf_df.index:
        expr_row = expr_df.loc[sample]
        tfidf_row = tfidf_df.loc[sample]

        if expression_threshold is not None:
            # Only keep genes with expression above the threshold
            valid_genes = expr_row[expr_row > expression_threshold].index
            tfidf_row = tfidf_row[valid_genes]

        sorted_genes = tfidf_row.sort_values(ascending=False).index.tolist()
        passage = f"{sample}: {' '.join(sorted_genes)}"
        passages.append(passage)

    with open(gene_passage_path, "w") as f:
        f.write("\n".join(passages))

    base, ext = os.path.splitext(gene_passage_path)
    gene_passage_text_path = f"{base}_text{ext}"

    # Write only the gene sequences (excluding sample name and colon)
    with open(gene_passage_text_path, "w") as f:
        f.write("\n".join([p.split(":")[1].strip() for p in passages]))

    return passages



def cluster_genes(expression_path: str, cluster_path: str,  
                  n_clusters: int = 100, random_state: int = 42) -> dict:
    """
    Clusters genes based on their expression profiles into a specified number of clusters.

    Parameters:
    -----------
    expression_path : str
        Path to the expression TSV file. The first column should contain gene names,
        and the first row should contain sample names.
    
    cluster_path : str
        Path to save the gene-to-cluster mapping as a TSV file.
        
    n_clusters : int
        Number of clusters to form. Default is 100.

    random_state : int
        Random seed for reproducibility. Default is 42.

    Returns:
    --------
    gene_to_cluster : dict
        A dictionary mapping each gene name to its assigned cluster ID.
    """
    from sklearn.cluster import KMeans
    # Load expression data
    expr_df = pd.read_csv(expression_path, sep="\t", index_col=0)

    # Transpose to shape (genes x samples)
    gene_matrix = expr_df.values
    gene_names = expr_df.index.tolist()

    # Cluster using KMeans
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init='auto')
    labels = kmeans.fit_predict(gene_matrix)

    # Map genes to their cluster
    gene_to_cluster = dict(zip(gene_names, labels))
    df = pd.DataFrame(gene_to_cluster.items(), columns=['gene', 'cluster'])
    df.to_csv(cluster_path, sep="\t", index=False)
    
    return gene_to_cluster




def dataset_split_and_save_to_dir(input_path: str, 
                                  test_size: float = 0.1,
                                  val_size: float = 0.1,
                                  random_state: int = 42,
                                  output_dir: str = "splits" 
                                ) -> Dict[str, List[str]]:
    """
    Splits a long text into word chunks, divides them into train/val/test splits,
    and saves each split as a separate tex file in the specified directory.

    Args:
        passage_path_config (Dict): Configuration dictionary containing paths to the input text file and output text files.
        passage_config (Dict): Configuration dictionary containing parameters for chunking and splitting.
    Returns:
        Dict[str, List[str]]: Dictionary containing "train", "val", and "test" splits.
    """
    from sklearn.model_selection import train_test_split
    
    with open(input_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]

    train_chunks, valTest_chunks = train_test_split(lines, 
                                                    test_size=(test_size+val_size), 
                                                               random_state=random_state)

    test_ratio = test_size / (test_size + val_size)
    val_chunks, test_chunks = train_test_split(valTest_chunks, test_size=test_ratio, 
                                               random_state=random_state)

    data_splits = {
        "train": train_chunks,
        "val": val_chunks,
        "test": test_chunks
    }

    for name, data in data_splits.items():
        file_path = Path(output_dir) / f"gene_passage_{name}.txt"
        with open(file_path, 'w') as f:
            f.write("\n".join(data))

    return data_splits



def chunk_tokenized_lines_with_overlap(input_path: str, 
                                       output_path: str, 
                                       chunk_size: Optional[int] = 512,
                                       stride: Optional[int] = 256,
                                       include_sample_id: Optional[bool] = False):
    """
    Processes a text file by splitting each line into overlapping chunks of tokens 
    and writes the result to a new file.

    Args:
        input_path (str): Path to the input file (one sentence or sequence per line).
        output_path (str): Path to the output file where chunks will be written.
        chunk_size (int, optional): Number of tokens per chunk. Default is 512.
        stride (int, optional): Number of tokens to stride over when creating chunks. Default is

    Returns:
        None
        The processed chunks are written to the output file.
    """

    with open(input_path, 'r') as f_in, open(output_path, 'w') as f_out:
        for line in f_in:
            sample_id, tokens = line.strip().split(':')
            tokens = tokens.strip().split()
            for i in range(0, len(tokens), stride):
                chunk = tokens[i:i + chunk_size]
                if chunk:
                    if include_sample_id:
                        f_out.write(f"{sample_id}: {' '.join(chunk)}\n")
                    else:
                        f_out.write(' '.join(chunk) + '\n')



def create_100_line_dataset(
    input_path: str,
    output_path: str,
    chunk_size: Optional[int] = 512,
    stride: Optional[int] = 256
):
    """
    Processes the first 100 lines of a file and splits them into overlapping token chunks.

    Args:
        input_path (str): Path to the input file.
        output_path (str): Output path for the dataset with 100 lines.
        chunk_size (int, optional): Number of tokens per chunk. Default is 512.
        stride (int, optional): Stride between chunks. Default is 256.
    """
    with open(input_path, 'r') as f_in, open(output_path, 'w') as f_out:
        for line_count, line in enumerate(f_in):
            if line_count >= 100:
                break
            tokens = line.strip().split()
            for i in range(0, len(tokens), stride):
                chunk = tokens[i:i + chunk_size]
                if chunk:
                    f_out.write(' '.join(chunk) + '\n')


def create_unique_word_dataset(
    input_path: str,
    output_path: str,
    chunk_size: Optional[int] = 512,
    stride: Optional[int] = 256,
    unique_word_threshold: Optional[int] = 4000,
    line_limit: Optional[int] = 1000
):
    """
    Processes a file and splits lines into overlapping token chunks until a
    cumulative unique word threshold is reached.

    Args:
        input_path (str): Path to the input file.
        output_path (str): Output path for the dataset limited by unique words.
        chunk_size (int, optional): Number of tokens per chunk. Default is 512.
        stride (int, optional): Stride between chunks. Default is 256.
        unique_word_threshold (int, optional): Unique word limit. Default is 4000.
        line_limit (int, optional): Maximum number of genes to process in each line. Default is 1000.
    """
    unique_words: Set[str] = set()
    threshold_reached = False

    with open(input_path, 'r') as f_in, open(output_path, 'w') as f_out:
        for line in f_in:
            if threshold_reached:
                break
            tokens = line.strip().split()
            for i in range(0, line_limit, stride):
                chunk = tokens[i:i + min(chunk_size, line_limit)]
                if not chunk:
                    continue
                unique_words.update(chunk)
                f_out.write(' '.join(chunk) + '\n')
                if len(unique_words) >= unique_word_threshold:
                    threshold_reached = True
                    break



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




def chunk_lines_with_sample_id(input_path: str,
                                    output_path: str,
                                    feature_array: np.ndarray,
                                    gene2idx: dict,
                                    sample2idx: dict,
                                    chunk_size: int = 512,
                                    stride: int = 256):
    """
    Processes a text file of sample IDs and gene tokens, chunks the tokens with overlap,
    retrieves feature vectors, and writes the results to a JSONL file.

    Parameters:
        input_path (str): Path to input file ("sample_id: token1 token2 ...").
        output_path (str): Path to output JSONL file.
        feature_array (np.ndarray): 2D array of shape (genes, samples).
        gene2idx (dict): Maps gene IDs to row indices.
        sample2idx (dict): Maps sample IDs to column indices.
        chunk_size (int): Number of tokens per chunk (default: 512).
        stride (int): Step between chunk starts (default: 256).
    """

    import json
    with open(input_path, 'r') as f_in, open(output_path, 'w') as f_out:
        for line in f_in:
            sample_id, tokens_str = line.strip().split(':')
            sample_id = sample_id.strip()
            token_ids = tokens_str.strip().split()

            if sample_id not in sample2idx:
                continue

            sample_idx = sample2idx[sample_id]

            for i in range(0, len(token_ids), stride):
                chunk = token_ids[i:i + chunk_size]
                if not chunk:
                    continue

                chunk_data = []
                for gene_id in chunk:
                    gene_idx = gene2idx.get(gene_id)
                    if gene_idx is None:
                        continue  # skip unknown gene
                    feature = feature_array[gene_idx, sample_idx].tolist()
                    chunk_data.append({"gene_id": gene_id, "feature": feature})

                if chunk_data:
                    f_out.write(json.dumps(chunk_data) + '\n')


def filter_and_save_by_column_match(df1_path, df2_path, output_path):
    """
    Filters rows in the second dataset (df2) based on whether the value 
    in the 'sample' column exists in the column names of the first dataset (df1).
    Saves the filtered dataframe to the given output_path.
    
    Args:
        df1_path (str): Path to the first dataset CSV/TSV.
        df2_path (str): Path to the second dataset CSV/TSV.
        output_path (str): Path to save the filtered dataset.
    """
    # Read datasets
    df1 = pd.read_csv(df1_path, sep='\t')
    df2 = pd.read_csv(df2_path, sep='\t')

    valid_samples = df1.columns[1:].tolist()

    # Filter df2 where 'sample' is in valid_samples
    filtered_df2 = df2[df2['sample'].isin(valid_samples)]

    # Save to file
    filtered_df2.to_csv(output_path, index=False, sep='\t')


def add_numeric_column(tsv_path, column_name, output_path):
    """
    Reads a TSV file, converts a specified column to numeric codes, 
    and saves the result to a new TSV file.
    
    Args:
        tsv_path (str): Path to the input TSV file.
        column_name (str): Name of the column to convert to numeric codes.
        output_path (str): Path to save the updated TSV file.
    """
    # Read the TSV file
    df = pd.read_csv(tsv_path, sep="\t")

    if column_name not in df.columns:
        raise ValueError(f"Column '{column_name}' not found in the TSV file.")

    # Convert column to numeric codes
    df[f"{column_name}_numeric"] = df[column_name].astype('category').cat.codes

    # Save the updated dataframe
    df.to_csv(output_path, sep="\t", index=False)



def show_column_distribution(df_path, column, output_dir):
    """
    Show the count distribution of classes in a given numeric column.
    
    Args:
        df_path (str): Path to the input DataFrame.
        column (str): Name of the numeric column to analyze.
        output_dir (str): Directory to save the distribution plot.
    """
    import matplotlib.pyplot as plt

    df_name = df_path.stem
    df = pd.read_csv(df_path, sep='\t')
    
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame.")

    value_counts = df[column].value_counts().sort_index()

    # Display counts
    print("Class Counts:")
    print(value_counts)

    # Plot bar chart
    plt.figure(figsize=(8, 5))
    y_max = max(value_counts) * 1.15
    plt.ylim(0, y_max)
    ax = value_counts.plot(kind="bar", color="skyblue", edgecolor="black")

    # Add numbers on top of each bar
    for i, count in enumerate(value_counts):
        ax.text(i, count + max(value_counts)*0.01, str(round(count*100/len(df),1)), ha='center', va='bottom')


    plt.title(f"Class Counts for '{column}'")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    filename = f"{output_dir}/{df_name}_{column}_distribution.png"
    plt.savefig(filename)
