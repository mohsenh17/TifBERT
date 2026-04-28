import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import torch
from torch.utils.data import DataLoader
from transformers import BertForMaskedLM, BertConfig
from safetensors.torch import load_file
from collections import defaultdict
import os
from pathlib import Path
from tqdm import tqdm
from models.dataset import GeneSequenceDataset
from config.load_config import load_config
import argparse

class EmbeddingExtractor:
    def __init__(self, model_path, dataset, output_dir, batch_size=32, device='cuda'):
        """
        Args:
            model_path: Path to trained model checkpoint directory
            dataset: Your GeneSequenceDataset (train or val)
            output_dir: Directory to save sample embeddings
            batch_size: Batch size for inference
            device: 'cuda' or 'cpu'
        """
        self.device = device
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Load model using your custom loading approach
        self.model = self.load_model(model_path)
        self.model.to(device)
        self.model.eval()
        
        # Create dataloader
        self.dataloader = DataLoader(
            dataset, 
            batch_size=batch_size, 
            shuffle=False,
            collate_fn=self.collate_fn
        )
    
    def load_model(self, model_path):
        """Load model using safetensors"""
        model_path = Path(model_path)
        
        # Load config
        config = BertConfig.from_pretrained(model_path)
        config.max_position_embeddings = 2048
        
        # Load model architecture (without weights)
        model = BertForMaskedLM(config)
        
        # Load safetensors checkpoint
        safetensor_path = model_path / "model.safetensors"
        if safetensor_path.exists():
            print(f"Loading weights from {safetensor_path}")
            state_dict = load_file(str(safetensor_path))
            model.load_state_dict(state_dict, strict=False)
        else:
            # Try pytorch_model.bin as fallback
            bin_path = model_path / "pytorch_model.bin"
            if bin_path.exists():
                print(f"Loading weights from {bin_path}")
                state_dict = torch.load(bin_path, map_location='cpu')
                model.load_state_dict(state_dict, strict=False)
            else:
                raise FileNotFoundError(f"No model weights found in {model_path}")
        
        print("Model loaded successfully!")
        return model
    
    def collate_fn(self, batch):
        """Custom collate function to handle sample_ids"""
        input_ids = torch.tensor([item['input_ids'] for item in batch])
        attention_mask = torch.tensor([item['attention_mask'] for item in batch])
        sample_ids = [item['sample_id'] for item in batch]
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'sample_ids': sample_ids
        }
    
    @torch.no_grad()
    def extract_embeddings(self):
        """Extract embeddings and group by sample_id"""
        # Dictionary to store embeddings for each sample
        sample_embeddings = defaultdict(lambda: {'cls': [], 'mean': []})
        
        for batch in tqdm(self.dataloader, desc="Extracting embeddings"):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            sample_ids = batch['sample_ids']
            
            # Get hidden states from BERT
            outputs = self.model.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            
            # Get last hidden state: (batch_size, seq_len, hidden_dim)
            hidden_states = outputs.last_hidden_state
            
            # Extract CLS token embedding (first token)
            cls_embeddings = hidden_states[:, 0, :]  # (batch_size, hidden_dim)
            
            # Calculate mean pooling (excluding padding tokens)
            # Expand attention mask for broadcasting
            attention_mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            
            # Sum embeddings and divide by number of non-padding tokens
            sum_embeddings = torch.sum(hidden_states * attention_mask_expanded, dim=1)
            sum_mask = torch.clamp(attention_mask_expanded.sum(dim=1), min=1e-9)
            mean_embeddings = sum_embeddings / sum_mask  # (batch_size, hidden_dim)
            
            # Move to CPU and group by sample_id
            cls_embeddings = cls_embeddings.cpu()
            mean_embeddings = mean_embeddings.cpu()
            
            for i, sample_id in enumerate(sample_ids):
                sample_embeddings[sample_id]['cls'].append(cls_embeddings[i])
                sample_embeddings[sample_id]['mean'].append(mean_embeddings[i])
        
        return sample_embeddings
    
    def save_embeddings(self, sample_embeddings):
        """Save embeddings for each sample as .pt files"""
        for sample_id, embeddings in tqdm(sample_embeddings.items(), desc="Saving embeddings"):
            # Stack embeddings to create n x d matrices
            cls_matrix = torch.stack(embeddings['cls'])  # (n, hidden_dim)
            mean_matrix = torch.stack(embeddings['mean'])  # (n, hidden_dim)
            
            # Save as dictionary
            save_dict = {
                'cls': cls_matrix,
                'mean': mean_matrix,
                'sample_id': sample_id,
                'num_windows': cls_matrix.shape[0]
            }
            
            # Save to file
            save_path = os.path.join(self.output_dir, f"{sample_id}.pt")
            torch.save(save_dict, save_path)
            #break
        
        print(f"Saved embeddings for {len(sample_embeddings)} samples to {self.output_dir}")
    
    def run(self):
        """Main method to extract and save embeddings"""
        print("Extracting embeddings...")
        sample_embeddings = self.extract_embeddings()
        
        print(f"Found {len(sample_embeddings)} unique samples")
        
        print("Saving embeddings...")
        self.save_embeddings(sample_embeddings)
        
        return sample_embeddings


# Usage example

def main(args=None):
    # Load config
    if args:
        config = load_config(args)
    else:
        config = load_config()

    # === Paths ===
    tokenizer_path = config['paths']['bert_tokenizer']
    #train_path = config['paths']['gene_passage']['gene_passage_train_chunked']
    train_path = config['paths']['gene_passage']['gene_passage_test_chunked']
    val_path = config['paths']['gene_passage']['gene_passage_val_chunked']
    pretrained_mlm_path = config['paths']['pretrained_mlm_model']
    
    batch_size = config['training']['batch_size']
    max_length = config['training']['max_length']
    
    # Output directories for embeddings
    train_embeddings_dir = Path(config['paths'].get('train_embeddings', 'embeddings/train'))
    val_embeddings_dir = Path(config['paths'].get('val_embeddings', 'embeddings/val'))
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Initialize dataset
    print("Loading datasets...")
    dataset = GeneSequenceDataset(
        tokenizer_path=tokenizer_path,
        train_path=train_path,
        val_path=val_path,
        max_length=max_length
    )
    
    train_ds, val_ds = dataset.get_datasets()
    print(f"Train dataset size: {len(train_ds)}")
    if val_ds:
        print(f"Validation dataset size: {len(val_ds)}")
    
    # Extract embeddings from training data
    print("\n" + "="*50)
    print("Extracting TRAIN embeddings")
    print("="*50)
    train_extractor = EmbeddingExtractor(
        model_path=pretrained_mlm_path,
        dataset=train_ds,
        output_dir=str(train_embeddings_dir),
        batch_size=batch_size,
        device=device
    )
    train_extractor.run()
    
    # Extract embeddings from validation data
    if val_ds is not None:
        print("\n" + "="*50)
        print("Extracting VALIDATION embeddings")
        print("="*50)
        val_extractor = EmbeddingExtractor(
            model_path=pretrained_mlm_path,
            dataset=val_ds,
            output_dir=str(val_embeddings_dir),
            batch_size=batch_size,
            device=device
        )
        val_extractor.run()
    
    print("\n" + "="*50)
    print("Embedding extraction completed!")
    print(f"Train embeddings saved to: {train_embeddings_dir}")
    if val_ds:
        print(f"Validation embeddings saved to: {val_embeddings_dir}")
    print("="*50)


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0] if args else None)