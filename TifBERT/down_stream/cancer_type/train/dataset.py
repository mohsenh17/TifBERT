import torch
from torch.utils.data import Dataset
from pathlib import Path
import numpy as np


class CancerEmbeddingDataset(Dataset):
    """Dataset for loading pre-computed embeddings with labels"""
    
    def __init__(self, embeddings_dir, use_cls=True, use_mean=True, max_windows=None):
        """
        Args:
            embeddings_dir: Directory containing .pt files
            use_cls: Whether to load CLS embeddings
            use_mean: Whether to load mean embeddings
            max_windows: Maximum number of windows to use (None = use all, or pad/truncate)
        """
        self.embeddings_dir = Path(embeddings_dir)
        self.use_cls = use_cls
        self.use_mean = use_mean
        self.max_windows = max_windows
        
        # Get all .pt files
        self.file_paths = sorted(list(self.embeddings_dir.glob("*.pt")))
        
        if len(self.file_paths) == 0:
            raise ValueError(f"No .pt files found in {embeddings_dir}")
        
        print(f"Found {len(self.file_paths)} samples in {embeddings_dir}")
        
        
    
    def __len__(self):
        return len(self.file_paths)
    
    def _pad_or_truncate(self, embeddings, target_length):
        """Pad or truncate embeddings to target length"""
        num_windows, embedding_dim = embeddings.shape
        
        if num_windows == target_length:
            return embeddings
        elif num_windows > target_length:
            # Truncate
            return embeddings[:target_length]
        else:
            # Pad with zeros
            padding = torch.zeros(target_length - num_windows, embedding_dim)
            return torch.cat([embeddings, padding], dim=0)
    
    def __getitem__(self, idx):
        # Load data
        file_path = self.file_paths[idx]
        data = torch.load(file_path)
        
        # Extract embeddings
        cls_emb = data.get('cls', None) if self.use_cls else None
        mean_emb = data.get('mean', None) if self.use_mean else None
        
        # Get label
        label = data.get('primary_disease_numeric', -1)
        
        # Determine target length
        if self.max_windows is not None:
            target_length = self.max_windows
            if cls_emb is not None:
                cls_emb = self._pad_or_truncate(cls_emb, target_length)
            if mean_emb is not None:
                mean_emb = self._pad_or_truncate(mean_emb, target_length)
        
        # Create return dictionary
        item = {
            'label': torch.tensor(label, dtype=torch.long),
            'sample_id': data.get('sample_id', f'sample_{idx}'),
            'num_windows': data.get('num_windows', cls_emb.shape[0] if cls_emb is not None else mean_emb.shape[0])
        }
        
        if cls_emb is not None:
            item['cls'] = cls_emb
        if mean_emb is not None:
            item['mean'] = mean_emb
        
        return item


def collate_fn(batch):
    """Custom collate function to handle variable-length sequences"""
    
    # Check if we need padding
    max_windows = max([item['num_windows'] for item in batch])
    
    cls_list = []
    mean_list = []
    labels = []
    sample_ids = []
    num_windows_list = []
    
    for item in batch:
        # Pad sequences to max_windows
        if 'cls' in item:
            cls_emb = item['cls']
            if cls_emb.shape[0] < max_windows:
                padding = torch.zeros(max_windows - cls_emb.shape[0], cls_emb.shape[1])
                cls_emb = torch.cat([cls_emb, padding], dim=0)
            cls_list.append(cls_emb)
        
        if 'mean' in item:
            mean_emb = item['mean']
            if mean_emb.shape[0] < max_windows:
                padding = torch.zeros(max_windows - mean_emb.shape[0], mean_emb.shape[1])
                mean_emb = torch.cat([mean_emb, padding], dim=0)
            mean_list.append(mean_emb)
        
        labels.append(item['label'])
        sample_ids.append(item['sample_id'])
        num_windows_list.append(item['num_windows'])
    
    # Stack into batches
    batch_dict = {
        'labels': torch.stack(labels),
        'sample_ids': sample_ids,
        'num_windows': torch.tensor(num_windows_list)
    }
    
    if cls_list:
        batch_dict['cls'] = torch.stack(cls_list)
    if mean_list:
        batch_dict['mean'] = torch.stack(mean_list)
    
    return batch_dict


if __name__ == "__main__":
    # Test the dataset
    dataset = CancerEmbeddingDataset(
        embeddings_dir="embeddings/train",
        use_cls=True,
        use_mean=True,
        max_windows=40
    )
    
    print(f"\nDataset length: {len(dataset)}")
    
    # Test single item
    item = dataset[0]
    print(f"\nSample item:")
    for key, value in item.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: shape {value.shape}, dtype {value.dtype}")
        else:
            print(f"  {key}: {value}")
    
    # Test dataloader
    from torch.utils.data import DataLoader
    
    dataloader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=collate_fn
    )
    
    batch = next(iter(dataloader))
    print(f"\nBatch:")
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: shape {value.shape}")
        else:
            print(f"  {key}: {len(value)} items")