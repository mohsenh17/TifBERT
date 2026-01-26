import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.data import dataset_split_and_save_to_dir

def main(args=None):
    if args:
        config = load_config(args)
    else:
        config = load_config()

    dataset_split_and_save_to_dir(
        input_path=config['paths']['gene_passage']['gene_passage_dataset'],
        test_size=config['gene_passage']['test_size'],
        val_size=config['gene_passage']['val_size'],
        random_state=config['gene_passage']['random_state'],
        output_dir=config['paths']['gene_passage']['gene_passage_dataset_dir']
    )



if __name__ == "__main__":
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)