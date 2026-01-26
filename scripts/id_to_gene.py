import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.data import replace_ids_with_gene_symbols

def main():
    # Load configuration
    config = load_config()

    # Extract paths
    datasets = ['gene_fpkm', 'gene_tpm', 
                'expected_count',]
    
    for dataset in datasets:
        input_path = config['paths'][f'{dataset}_qc_filtered']
        mapping_path = config['paths']['gene_mapping']
        output_path = config['paths'][f'{dataset}_qc_filtered_gene']

        replace_ids_with_gene_symbols(
            dataset_path=input_path,
            mapping_path=mapping_path,
            output_path=output_path
        )

        print(f"Gene IDs replaced with symbols for {dataset}. Output saved to {output_path}")

if __name__ == "__main__":
    main()