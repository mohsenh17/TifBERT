import os
import pandas as pd
from typing import Optional
import numpy as np

def create_gene_passages(tfidf_path: str, expression_path: str,
                         gene_passage_path: str,
                         expression_threshold: float = None) -> list:
    """
    Creates gene passages for each sample by sorting genes based on their TF-IDF values.
    Optionally, only includes genes whose expression is above a threshold for that sample.

    Each passage starts with the sample name, followed by a colon, and then the gene names
    sorted in descending order of TF-IDF values for that sample.

    Parameters
    ----------
    tfidf_path : str
        Path to the TF-IDF TSV file. The file should have genes as rows and samples as columns.
    expression_path : str
        Path to the expression TSV file with the same format: genes as rows, samples as columns.
    gene_passage_path : str
        Path to save the output passages file.
    expression_threshold : float, optional
        If provided, only genes with expression values above this threshold for the sample
        are included in the passage.

    Returns
    -------
    passages : list of str
        Each element is a passage string in the format: "sample_name: gene1 gene2 ...".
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
            tokens = list(dict.fromkeys(tokens.strip().split()))
            for i in range(0, len(tokens), chunk_size - stride):
                chunk = tokens[i:i + chunk_size]
                if chunk:
                    if include_sample_id:
                        f_out.write(f"{sample_id}: {' '.join(chunk)}\n")
                    else:
                        f_out.write(' '.join(chunk) + '\n')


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



def create_gene_passages_from_expression(expression_path: str, output_path: str) -> list:
    """
    Creates gene passages by sorting genes based on their expression values for each sample.

    The input expression file should have:
        - Genes as rows (first column = gene names)
        - Samples as columns (first row = sample names)

    Each passage starts with the sample name, followed by a colon, and then the
    gene names sorted in descending order of expression for that sample.

    Parameters
    ----------
    expression_path : str
        Path to the expression TSV file (genes x samples).
    output_path : str
        Path to save the generated passages (text file).

    Returns
    -------
    passages : list of str
        Each element is a string of the form:
        "Sample1: GENE_A GENE_B GENE_C ..."
    """
    # Load expression data
    expr_df = pd.read_csv(expression_path, sep="\t", index_col=0)

    # Transpose: rows = samples, columns = genes
    expr_df = expr_df.T

    passages = []
    for sample in expr_df.index:
        # Sort genes for this sample
        sorted_genes = expr_df.loc[sample].sort_values(ascending=False).index.tolist()
        passage = f"{sample}: {' '.join(sorted_genes)}"
        passages.append(passage)

    # Write full passages
    with open(output_path, "w") as f:
        f.write("\n".join(passages))

    

    return passages
