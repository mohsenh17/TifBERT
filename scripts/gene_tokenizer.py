import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.tokenization.train_tokenizer import train_wordlevel_tokenizer


def main(args = None):
    if args:
        config = load_config(args)
    else:
        config = load_config()
    train_wordlevel_tokenizer(
        file_paths=[config['paths']['gene_passage']['gene_passage_train_chunked'],
                    config['paths']['gene_passage']['gene_passage_val_chunked'],
                    config['paths']['gene_passage']['gene_passage_test_chunked']
                    ],
        word_level_token_path=config['paths']['word_level_tokenizer'],
        bert_token_path=config['paths']['bert_tokenizer'],
        vocab_size=config['tokenizer']['word_level']['vocab_size'],
        min_frequency=config['tokenizer']['word_level']['min_frequency'],
        special_tokens=config['tokenizer']['word_level']['special_tokens'],
                    
    )



if __name__ == "__main__":
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)