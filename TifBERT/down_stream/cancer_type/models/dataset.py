import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[3]))

from datasets import load_dataset
from transformers import BertTokenizerFast
from torch.utils.data import Dataset
import numpy as np
import torch

class GeneBERTDataset:
    def __init__(self, tokenizer_path, train_path, val_path=None, max_length=512):
        self.tokenizer = BertTokenizerFast.from_pretrained(tokenizer_path)
        self.max_length = max_length
        self.train_path = str(train_path)
        self.val_path = str(val_path)

    def tokenize_fn(self, examples):
        return self.tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length
        )

    def get_datasets(self):
        train_ds = load_dataset('text', data_files={'train': self.train_path})['train']
        train_ds = train_ds.map(self.tokenize_fn, batched=True, remove_columns=["text"])
        
        val_ds = None
        if self.val_path:
            val_ds = load_dataset('text', data_files={'validation': self.val_path})['validation']
            val_ds = val_ds.map(self.tokenize_fn, batched=True, remove_columns=["text"])

        return train_ds, val_ds

    def get_tokenizer(self):
        return self.tokenizer



class GeneBERTExtendedDataset(Dataset):
    def __init__(self, tokenizer_path, train_path, val_path=None, feature_matrix_path=None, max_length=512):
        self.tokenizer = BertTokenizerFast.from_pretrained(tokenizer_path)
        self.max_length = max_length
        self.train_path = str(train_path)
        self.val_path = val_path
        self.feature_pt = torch.load(feature_matrix_path)
        self.gene2idx = {gene: idx for idx, gene in enumerate(self.feature_pt["gene_names"])}
        self.sample2idx = {sample: idx for idx, sample in enumerate(self.feature_pt["sample_names"])}

    def tokenize_and_add_features(self, examples):
        input_ids_batch = []
        attention_mask_batch = []
        gene_features_batch = []  
        token_type_ids_batch = []
        sample_ids_batch = [] 

        for line in examples["text"]:
            line = line.strip()
            sample_id, genes_str = line.split(":")
            
            sample_id = sample_id.strip()
            gene_ids = genes_str.strip().split()
            sample_idx = self.sample2idx.get(sample_id)
            
            tokenized = self.tokenizer(
                gene_ids,
                is_split_into_words=True,
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_attention_mask=True,
            )

            token_to_gene_idx = []
            for word_idx, word_id in enumerate(tokenized.word_ids()):
                # word_idx -> position in tokenized input
                # word_id  -> index of the word in your original gene_ids list
                if word_id is None:
                    token_to_gene_idx.append(None)  # e.g., [CLS], [SEP], or padding
                else:
                    token_to_gene_idx.append(word_id)

            # Collect gene features
            feature_dim = self.feature_pt['tensor'].shape[2]
            features = np.zeros((self.max_length, feature_dim), dtype=np.float32)

            CLS_FEATURES = np.full(feature_dim, -1.0, dtype=np.float32)  # All -1s
            SEP_FEATURES = np.full(feature_dim, -2.0, dtype=np.float32)  # All -2s  
            PAD_FEATURES = np.full(feature_dim, -3.0, dtype=np.float32)  # All -3s
            UNK_FEATURES = np.full(feature_dim, -4.0, dtype=np.float32)  # All -4s for unknown genes

            for token_pos, gene_idx_in_list in enumerate(token_to_gene_idx):
                if gene_idx_in_list is None:
                    # Check if it's CLS, SEP, or PAD based on token_pos and attention_mask
                    if token_pos == 0:  # Usually CLS
                        features[token_pos] = CLS_FEATURES
                    elif tokenized["attention_mask"][token_pos] == 0:  # Padding
                        features[token_pos] = PAD_FEATURES
                    else:  # SEP or other special tokens
                        features[token_pos] = SEP_FEATURES
                else:
                    gene_id = gene_ids[gene_idx_in_list]
                    gene_idx = self.gene2idx.get(gene_id)
                    if gene_idx is not None and sample_idx is not None:
                        features[token_pos] = self.feature_pt['tensor'][gene_idx, sample_idx].numpy()
                    else:
                        features[token_pos] = UNK_FEATURES  # Unknown gene

            sample_ids_batch.append(sample_id)
            input_ids_batch.append(tokenized["input_ids"])
            attention_mask_batch.append(tokenized["attention_mask"])
            gene_features_batch.append(features)  
            token_type_ids_batch.append(tokenized.get("token_type_ids", [0] * self.max_length))

        return {
            "input_ids": input_ids_batch,              # List of [max_length]
            "attention_mask": attention_mask_batch,    # List of [max_length]
            "token_type_ids": token_type_ids_batch,    # List of [max_length]
            "gene_features": gene_features_batch,      # List of [max_length, feature_dim]
            "gene_features_labels": gene_features_batch,      # List of [max_length, feature_dim]
            "sample_ids": sample_ids_batch              # List of sample IDs
        }

    def get_datasets(self):
        train_ds = load_dataset('text', data_files={'train': self.train_path})['train']
        train_ds = train_ds.map(self.tokenize_and_add_features, batched=True, remove_columns=["text"])
        
        # Set format to return tensors
        train_ds.set_format(type='torch', columns=['input_ids', 'attention_mask', 'token_type_ids', 'gene_features', 'sample_ids', 'gene_features_labels'])

        val_ds = None
        if self.val_path!= None:
            val_ds = load_dataset('text', data_files={'validation': str(self.val_path)})['validation']
            val_ds = val_ds.map(self.tokenize_and_add_features, batched=True, remove_columns=["text"])
            val_ds.set_format(type='torch', columns=['input_ids', 'attention_mask', 'token_type_ids', 'gene_features', 'sample_ids', 'gene_features_labels'])
        
        return train_ds, val_ds

    def get_tokenizer(self):
        return self.tokenizer


class GeneSequenceDataset:
    def __init__(self, tokenizer_path, train_path, val_path=None, max_length=512):
        self.tokenizer = BertTokenizerFast.from_pretrained(tokenizer_path)
        self.max_length = max_length
        self.train_path = str(train_path)
        self.val_path = str(val_path)

    def parse_line(self, line):
        """Parse a line to extract sample_id and gene sequence"""
        parts = line.split(':', 1)
        if len(parts) == 2:
            sample_id = parts[0].strip()
            gene_sequence = parts[1].strip()
            return sample_id, gene_sequence
        return None, line.strip()

    def tokenize_fn(self, examples):
        tokenized = self.tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length
        )
        # Preserve sample_id in the tokenized output
        tokenized["sample_id"] = examples["sample_id"]
        return tokenized

    def preprocess_dataset(self, dataset):
        """Extract sample_id from text lines"""
        def extract_sample_id(examples):
            sample_ids = []
            texts = []
            for line in examples["text"]:
                sample_id, text = self.parse_line(line)
                sample_ids.append(sample_id if sample_id else "unknown")
                texts.append(text)
            return {"sample_id": sample_ids, "text": texts}
        
        dataset = dataset.map(extract_sample_id, batched=True)
        return dataset

    def get_datasets(self):
        train_ds = load_dataset('text', data_files={'train': self.train_path})['train']
        train_ds = self.preprocess_dataset(train_ds)
        train_ds = train_ds.map(self.tokenize_fn, batched=True, remove_columns=["text"])
        
        val_ds = None
        if self.val_path:
            val_ds = load_dataset('text', data_files={'validation': self.val_path})['validation']
            val_ds = self.preprocess_dataset(val_ds)
            val_ds = val_ds.map(self.tokenize_fn, batched=True, remove_columns=["text"])

        return train_ds, val_ds

if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from config.load_config import load_config
    
    if len(sys.argv) > 1:
        config_path = sys.argv[1]
        config = load_config(config_path)
    else:
        config = load_config()
    
    # Paths
    tokenizer_path = config['paths']['bert_tokenizer']
    train_path = config['paths']['gene_passage']['gene_passage_train_chunked']
    val_path = config['paths']['gene_passage']['gene_passage_val_chunked']

    output_model_path = config['training']['final_model_dir']
    output_dir = config['training']['checkpoint_dir'] 
    mlm_probability = config['training']['mlm_probability']
    batch_size = config['training']['batch_size']
    num_epochs = config['training']['num_epochs']
    max_length = config['training']['max_length']
    feature_matrix_path = config['paths']['gene_expression_tensor'] 
    # Create an instance of the Dataset
    """if len(sys.argv) > 1:
        dataset = GeneBERTExtendedDataset(tokenizer_path, train_path, val_path, feature_matrix_path)
    else:
        dataset = GeneBERTDataset(tokenizer_path, train_path, val_path)"""

    dataset = GeneSequenceDataset(tokenizer_path, train_path, val_path)
    # Retrieve tokenized datasets
    train_ds, val_ds = dataset.get_datasets()
    print(train_ds[2])
    print(train_ds.shape)
    print(f"Training dataset: {len(train_ds)} samples")
    if val_ds:
        print(f"Validation dataset: {len(val_ds)} samples")
    else:
        print("No validation dataset provided.")

    # Optionally: print tokenizer info
    tokenizer = dataset.get_tokenizer()
    print(f"Tokenizer vocab size: {tokenizer.vocab_size}")