import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.data import split_file_by_id

def main(args=None):
    if args:
        config = load_config(args)
    else:
        config = load_config()
    
    for key in ['train', 'val', 'test']:    
        split_file_by_id(
            input_path=config['paths']['gene_passage'][f'gene_passage_{key}_chunked'],
            output_dir=config['paths']['gene_passage']['gene_passage_id_splited_dir']
        )



if __name__ == "__main__":
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)