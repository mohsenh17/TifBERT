import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.data import GTEx_create_sample_tissue_tsv

def main(args=None):
    if args:
        config = load_config(args)
    else:
        config = load_config()

    GTEx_create_sample_tissue_tsv(
        sample_attr_path=config['paths']['sample_attributes'],
        output_tsv_path=config['paths']['sample_tissue']
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)