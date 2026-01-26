import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.data import create_gene_passages

def main(args=None):
    if args:
        config = load_config(args)
    else:
        config = load_config()

    create_gene_passages(
        tfidf_path=config['paths']['zscore_dataset'],
        expression_path=config['paths']['zscore_dataset'],
        gene_passage_path=config['paths']['gene_passage']['gene_passage_dataset'],
        expression_threshold=config['gene_passage']['expression_threshold'],

    ) 



if __name__ == "__main__":
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)