import pandas as pd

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
