import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.data import filter_by_tokenizer_vocab

def main(args=None):
    if args:
        config = load_config(args)
    else:
        config = load_config()

    input_path = config['paths']['expected_count_hugo']
    tokenizer_json_path = config['paths']['word_level_tokenizer']
    output_path = config['paths']['expected_count_hugo_vocab']

    filter_by_tokenizer_vocab(
        dataset_path=input_path,
        tokenizer_json_path=tokenizer_json_path,
        output_path=output_path
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)