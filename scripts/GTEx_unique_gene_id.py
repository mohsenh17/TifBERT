import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.data import keep_one_transcript_per_gene_log2

def main(args=None):
    if args:
        config = load_config(args)
    else:
        config = load_config()
    input_path = config['paths'][f'raw_gene_expected_count']
    output_path = config['paths'][f'clean_gene_expected_count']
    keep_one_transcript_per_gene_log2(
        input_file=input_path,
        output_file=output_path
    )
    print(f"Processed file saved to {output_path}")

    
if __name__ == "__main__":
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)