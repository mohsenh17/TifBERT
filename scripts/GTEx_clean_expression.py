import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.data import clean_expression_matrix

def main(args=None):
    if args:
        config = load_config(args)
    else:
        config = load_config()

    # Extract paths and QC parameters
    input_path = config['paths']['expected_count_hugo_vocab']
    output_path = config['paths'][f'expected_count_filtered']
    gene_qc_params = config['gene_qc']

    clean_df = clean_expression_matrix(
        input_path=input_path,
        clean_output_path=output_path,
        gene_qc_params=gene_qc_params
    )

    print("Expression matrix cleaned and saved.")
    print(f"Final shape: {clean_df.shape}")

if __name__ == "__main__":
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)
