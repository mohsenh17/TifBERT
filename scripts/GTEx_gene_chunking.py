import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.data import chunk_tokenized_lines_with_overlap

def main(args=None):
    if args:
        config = load_config(args)
    else:
        config = load_config()
    # Load configuration
    chunk_tokenized_lines_with_overlap(
        input_path=config['paths']['gene_passage_sample'],
        output_path=config['paths']['gene_passage_sample_chunked'],
        chunk_size=config['gene_passage']['chunk_size'],
        stride=config['gene_passage']['stride_length'],
        include_sample_id=config['gene_passage']['include_sample_id']
    )



if __name__ == "__main__":
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)
    