from typing import List, Dict
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.normalizers import NFKC
from tokenizers.pre_tokenizers import PreTokenizer, WhitespaceSplit
from tokenizers.trainers import WordLevelTrainer
from tokenizers.processors import BertProcessing
from transformers import BertTokenizerFast


def train_wordlevel_tokenizer(
    file_paths: List[str],
    word_level_token_path: str,
    bert_token_path: str,
    vocab_size: int = 30000,
    min_frequency: int = 2,
    special_tokens: List[str]= ["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"],
) -> Tokenizer:
    """
    Trains a WordLevel tokenizer on the given text files and saves it to a file.

    Args:
        file_paths (List[str]): List of paths to training text files.
        token_path (str): Path to save the raw tokenizer JSON file.
        bert_token_path (str): Path to save the HF-compatible tokenizer directory.
        vocab_size (int): Size of the vocabulary.
        min_frequency (int): Minimum frequency for a token to be included in the vocabulary.
        special_tokens (List[str]): List of special tokens to include in the tokenizer.
        

    Returns:
        Tokenizer: The trained WordLevel tokenizer instance.
    """
    
    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.normalizer = NFKC()
    tokenizer.pre_tokenizer = WhitespaceSplit()

    trainer = WordLevelTrainer(
        vocab_size = vocab_size,
        special_tokens = special_tokens,
        min_frequency = min_frequency,
    )
    
    tokenizer.train([str(f) for f in file_paths], trainer)

    tokenizer.post_processor = BertProcessing(
        ("[SEP]", tokenizer.token_to_id("[SEP]")),
        ("[CLS]", tokenizer.token_to_id("[CLS]")),
    )

    tokenizer.save(str(word_level_token_path))

    fast_tokenizer = BertTokenizerFast(
        tokenizer_file=str(word_level_token_path),
        unk_token="[UNK]", pad_token="[PAD]",
        cls_token="[CLS]", sep_token="[SEP]",
        mask_token="[MASK]"
    )
    fast_tokenizer.save_pretrained(str(bert_token_path))

    return tokenizer