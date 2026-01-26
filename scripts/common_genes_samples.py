import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.data import intersect_genes_and_samples_across_tsvs  # the function you defined


def main():
    """
    Loads QC-filtered dataset paths from config, and finds common genes and samples.

    Returns:
        dict: A dictionary with keys 'common_genes' and 'common_samples'.
    """
    config = load_config()
    
    if dataset_keys is None:
        dataset_keys = ["batch_norm", 'gene_fpkm', 'gene_tpm', 
                        'expected_count', 'gene_norm_count']
    
    datasets_paths = [
        config['paths'][f'{dataset}_qc_filtered'] for dataset in dataset_keys
    ]
    
    result = intersect_genes_and_samples_across_tsvs(
        datasets_paths=datasets_paths,
        output_dir=config['paths']['processed_dataset_dir'],
    )

    print("Common genes:", len(result['common_genes']))
    print("Common samples:", len(result['common_samples']))
    
    return result


if __name__ == "__main__":
    main()
    