import pandas as pd
from typing import List, Set
from pathlib import Path
import math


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



def keep_one_transcript_per_gene_log2(input_file: str, output_file: str) -> None:
    """
    Keep only the first occurrence of each gene ID in a tab-delimited file
    and apply log2(value + 1) transformation to sample values.

    The input file is expected to have the following structure:
        Column 1: transcript_id
        Column 2: gene_id
        Columns 3+: numeric sample expression values

    For each gene_id, only the first encountered row is retained.
    The transcript_id column is discarded in the output.

    Output format:
        Column 1: gene_id
        Columns 2+: log2-transformed sample values

    Parameters
    ----------
    input_file : str
        Path to the input tab-delimited text file.
    output_file : str
        Path to the output file containing one row per gene.

    Returns
    -------
    None
    """
    seen: Set[str] = set()

    with open(input_file, "r") as fin, open(output_file, "w") as fout:
        # Read and write header
        header = fin.readline().rstrip("\n").split("\t")
        new_header = ["sample"] + header[2:]
        fout.write("\t".join(new_header) + "\n")
        
        for line in fin:
            cols = line.rstrip("\n").split("\t")
            gene_id: str = cols[1]

            if gene_id not in seen:
                seen.add(gene_id)

                # Apply log2(value + 1) to sample columns
                transformed_values = [
                    str(round(math.log2(float(value) + 1), 2)) for value in cols[2:]
                ]

                fout.write("\t".join([gene_id] + transformed_values) + "\n")


def GTEx_replace_ids_with_gene_symbols(dataset_path: str, mapping_path: str, output_path: str) -> None:
    mapping_df = pd.read_csv(mapping_path, sep="\t")
    dataset_df = pd.read_csv(dataset_path, sep="\t")

    # Validate schema
    assert 'sample' in dataset_df.columns, "Dataset must contain a 'sample' column"
    assert 'id' in mapping_df.columns and 'gene' in mapping_df.columns, \
        "Mapping file must contain 'id' and 'gene' columns"

    # Strip Ensembl version suffix (e.g., ENSG...14 → ENSG...)
    dataset_df['sample_stripped'] = dataset_df['sample'].str.replace(r'\.\d+$', '', regex=True)
    mapping_df['id_stripped'] = mapping_df['id'].str.replace(r'\.\d+$', '', regex=True)

    # Merge
    merged_df = dataset_df.merge(
        mapping_df,
        left_on='sample_stripped',
        right_on='id_stripped',
        how='left'
    )

    # Drop rows where gene symbol is missing
    before = len(merged_df)
    merged_df = merged_df.dropna(subset=['gene'])
    after = len(merged_df)

    print(f"Dropped {before - after} rows with unknown gene symbols.")

    # Replace sample with gene symbol
    merged_df['sample'] = merged_df['gene']

    # Drop helper + mapping columns safely
    drop_cols = ['sample_stripped', 'id', 'id_stripped', 'gene', 'chrom', 'chromStart', 'chromEnd', 'strand']
    merged_df = merged_df.drop(columns=[c for c in drop_cols if c in merged_df.columns])

    merged_df.to_csv(output_path, sep="\t", index=False)
    print(f"File saved: {output_path}")


import json
import pandas as pd

def filter_by_tokenizer_vocab(
    dataset_path: str,
    tokenizer_json_path: str,
    output_path: str,
    gene_column: str = "sample",
    drop_special_tokens: bool = True,
) -> None:
    """
    Keeps only rows whose gene is present in a WordLevel tokenizer vocabulary.

    Parameters
    ----------
    dataset_path : str
        Path to TSV dataset containing genes.
    tokenizer_json_path : str
        Path to wordlevel-tokenizer.json
    output_path : str
        Output TSV path with only in-vocab genes
    gene_column : str
        Column name containing gene symbols (default: 'sample')
    drop_special_tokens : bool
        Whether to exclude special tokens like [PAD], [CLS], etc.
    """

    # 1. Load tokenizer vocab
    with open(tokenizer_json_path, "r") as f:
        tok = json.load(f)

    vocab = tok["model"]["vocab"]
    vocab_tokens = set(vocab.keys())

    if drop_special_tokens and "added_tokens" in tok:
        special = {t["content"] for t in tok["added_tokens"] if t.get("special", False)}
        vocab_tokens = vocab_tokens - special

    print(f"Loaded {len(vocab_tokens)} vocab tokens.")

    # 2. Load dataset
    df = pd.read_csv(dataset_path, sep="\t")

    assert gene_column in df.columns, f"Column '{gene_column}' not found in dataset."

    # 3. Filter
    before = len(df)
    df_filtered = df[df[gene_column].isin(vocab_tokens)]
    after = len(df_filtered)

    print(f"Kept {after}/{before} rows ({after/before:.1%}) in tokenizer vocab.")

    # 4. Save
    df_filtered.to_csv(output_path, sep="\t", index=False)
    print(f"Saved filtered dataset to: {output_path}")

import json
import pandas as pd

def filter_by_tokenizer_vocab(
    dataset_path: str,
    tokenizer_json_path: str,
    output_path: str,
    gene_column: str = "sample",
) -> None:
    """
    Keeps only rows whose gene is present in a WordLevel tokenizer vocabulary.

    Parameters
    ----------
    dataset_path : str
        Path to TSV dataset containing genes.
    tokenizer_json_path : str
        Path to wordlevel-tokenizer.json
    output_path : str
        Output TSV path with only in-vocab genes
    gene_column : str
        Column name containing gene symbols (default: 'sample')
    drop_special_tokens : bool
        Whether to exclude special tokens like [PAD], [CLS], etc.
    """

    # 1. Load tokenizer vocab
    with open(tokenizer_json_path, "r") as f:
        tok = json.load(f)

    vocab = tok["model"]["vocab"]
    vocab_tokens = set(vocab.keys())


    print(f"Loaded {len(vocab_tokens)} vocab tokens.")

    # 2. Load dataset
    df = pd.read_csv(dataset_path, sep="\t")

    assert gene_column in df.columns, f"Column '{gene_column}' not found in dataset."

    # 3. Filter
    before = len(df)
    df_filtered = df[df[gene_column].isin(vocab_tokens)]
    after = len(df_filtered)

    print(f"Kept {after}/{before} rows ({after/before:.1%}) in tokenizer vocab.")

    # 4. Save
    df_filtered.to_csv(output_path, sep="\t", index=False)
    print(f"Saved filtered dataset to: {output_path}")



def GTEx_create_sample_tissue_tsv(
    sample_attr_path: str,
    output_tsv_path: str = "gtex_sample_tissue.tsv"
):
    """
    Create a TSV with columns: SAMPID, SMTS, SMTSD from GTEx sample attributes.

    Parameters
    ----------
    sample_attr_path : str
        Path to GTEx_Analysis_v10_Annotations_SampleAttributesDS.txt
    output_tsv_path : str
        Path where the TSV will be written.
    """

    # Load sample attributes
    df = pd.read_csv(sample_attr_path, sep="\t")

    # Required columns
    required_cols = ["SAMPID", "SMTS", "SMTSD"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Subset and drop duplicates / empty sample IDs
    out_df = (
        df[required_cols]
        .dropna(subset=["SAMPID"])
        .drop_duplicates()
        .sort_values("SAMPID")
        .reset_index(drop=True)
    )

    # Write TSV
    out_df.to_csv(output_tsv_path, sep="\t", index=False)

    print(f"Saved {len(out_df)} rows to {output_tsv_path}")


# Example usage:
# create_sample_tissue_tsv(
#     "GTEx_Analysis_v10_Annotations_SampleAttributesDS.txt",
#     "gtex_sample_tissue.tsv"
# )
