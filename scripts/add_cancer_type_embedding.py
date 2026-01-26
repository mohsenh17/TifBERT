import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.data import add_cancer_type_to_embeddings

def main(args=None):
    if args:
        config = load_config(args)
    else:
        config = load_config()
    
    add_cancer_type_to_embeddings(
        pt_file=config['paths']['embedding_file'],
        tsv_file=config['paths']['cancer_type']['cancer_type_common_samples_numeric'],
    )



if __name__ == "__main__":
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)