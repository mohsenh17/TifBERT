import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.data import cluster_genes
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    # Load configuration
    config = load_config()

    gene_clusters = cluster_genes(
        expression_path=config['paths']['batch_norm_qc_filtered_common'],
        cluster_path=config['paths']['gene_cluster_mapping'],
        n_clusters=60,
    )


    plt.figure(figsize=(10,4))
    sns.countplot(x=gene_clusters)
    plt.title('Number of Genes per Cluster (K=60)')
    plt.xlabel('Cluster ID')
    plt.ylabel('Gene Count')
    plt.xticks(rotation=90)
    plt.tight_layout()

    plt.savefig('gene_clusters_60.png')
if __name__ == "__main__":
    main()