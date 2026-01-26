import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.data import compute_gene_zscore

def main(args=None):
    if args:
        config = load_config(args)
    else:
        config = load_config()

    compute_gene_zscore(
        dataset_path=config['paths']['expected_count_qc_filtered_common'],
        zscore_path=config['paths']['zscore_dataset']
    )



if __name__ == "__main__":
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)