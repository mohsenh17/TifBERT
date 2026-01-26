import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.data import clean_expression_matrix

def main():
    # Load configuration
    config = load_config()

    # Extract paths and QC parameters
    datasets = ["batch_norm", 'gene_fpkm', 'gene_tpm', 
                'expected_count', 'gene_norm_count']
    for dataset in datasets[3:]:
        input_path = config['paths'][dataset]
        output_path = config['paths'][f'{dataset}_qc_filtered']
        gene_qc_params = config['gene_qc']

        clean_df = clean_expression_matrix(
            input_path=input_path,
            clean_output_path=output_path,
            gene_qc_params=gene_qc_params
        )

        print("Expression matrix cleaned and saved.")
        print(f"Final shape: {clean_df.shape}")

if __name__ == "__main__":
    main()
