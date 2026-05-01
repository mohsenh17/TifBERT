import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
import json


ENDPOINTS = ['OS', 'PFI', 'DSS', 'DFI']



class SurvivalEmbeddingDataset(Dataset):
    def __init__(
        self,
        embeddings_dir: str,
        endpoint: str    = 'OS',
        use_cls: bool    = True,
        use_mean: bool   = True,
        max_windows: int = 40,
        manifest_path: str = None,   # ← pass this; falls back to glob if None
    ):
        assert endpoint in ('OS', 'PFI', 'DSS', 'DFI')
        self.endpoint    = endpoint
        self.use_cls     = use_cls
        self.use_mean    = use_mean
        self.max_windows = max_windows

        # ── Load file list from manifest or fall back to glob ─────────────────
        if manifest_path and Path(manifest_path).exists():
            with open(manifest_path) as f:
                self.file_paths = [Path(p) for p in json.load(f)]
            print(f"[{endpoint}] Loaded {len(self.file_paths)} samples from manifest")
        else:
            # Fallback: glob + runtime check (slower, only for backward compat)
            print("Warning: no manifest found, falling back to runtime filtering")
            self.file_paths = self._filter_by_glob(embeddings_dir, endpoint)

        if not self.file_paths:
            raise ValueError(f"No valid samples found for endpoint {endpoint}")

        # Report event rate from the manifest files (cheap — reads just the key)
        events = []
        for p in self.file_paths:
            d = torch.load(p, map_location='cpu')
            events.append(d.get(endpoint, 0))
        print(f"[{endpoint}] Event rate: {sum(events)/len(events):.2%}")

    def _filter_by_glob(self, embeddings_dir, endpoint):
        """Runtime fallback — checks each file has valid survival keys."""
        valid = []
        for p in sorted(Path(embeddings_dir).glob("*.pt")):
            d  = torch.load(p, map_location='cpu')
            ev = d.get(endpoint)
            t  = d.get(f"{endpoint}_time")
            if ev is not None and t is not None and t > 0 and ev in (0, 1):
                valid.append(p)
        return valid

    def __len__(self):
        return len(self.file_paths)

    def _pad_or_trunc(self, emb, L):
        n, d = emb.shape
        if n == L:   return emb
        if n  > L:   return emb[:L]
        return torch.cat([emb, torch.zeros(L - n, d)], dim=0)

    def __getitem__(self, idx):
        data     = torch.load(self.file_paths[idx], map_location='cpu')
        cls_emb  = data.get('cls',  None) if self.use_cls  else None
        mean_emb = data.get('mean', None) if self.use_mean else None

        if cls_emb  is not None: cls_emb  = self._pad_or_trunc(cls_emb,  self.max_windows)
        if mean_emb is not None: mean_emb = self._pad_or_trunc(mean_emb, self.max_windows)

        item = {
            'event'     : torch.tensor(data[self.endpoint],            dtype=torch.float32),
            'time'      : torch.tensor(data[f'{self.endpoint}_time'],  dtype=torch.float32),
            'sample_id' : str(data.get('sample_id', '')),
        }
        if cls_emb  is not None: item['cls']  = cls_emb
        if mean_emb is not None: item['mean'] = mean_emb
        return item

def survival_collate_fn(batch):
    """Collate — identical pattern to your existing collate_fn."""
    keys = batch[0].keys()
    out  = {}
    for k in keys:
        if k in ('cls', 'mean'):
            out[k] = torch.stack([b[k] for b in batch])
        elif k == 'sample_id':
            out[k] = [b[k] for b in batch]
        else:
            out[k] = torch.stack([b[k] for b in batch])
    return out


class SurvivalEmbeddingDatasetPred(Dataset):
    def __init__(
        self,
        embeddings_dir: str,
        endpoint: str    = 'OS',
        use_cls: bool    = True,
        use_mean: bool   = True,
        max_windows: int = 40,
        manifest_path: str = None,  
    ):
        assert endpoint in ('OS', 'PFI', 'DSS', 'DFI')
        self.endpoint    = endpoint
        self.use_cls     = use_cls
        self.use_mean    = use_mean
        self.max_windows = max_windows

        # ── Load file list from manifest or fall back to glob ─────────────────
        if manifest_path and Path(manifest_path).exists():
            with open(manifest_path) as f:
                self.file_paths = [Path(p) for p in json.load(f)]
            print(f"[{endpoint}] Loaded {len(self.file_paths)} samples from manifest")
        else:
            # Fallback: glob + runtime check (slower, only for backward compat)
            print("Warning: no manifest found, falling back to runtime filtering")
            self.file_paths = self._filter_by_glob(embeddings_dir, endpoint)

        if not self.file_paths:
            raise ValueError(f"No valid samples found for endpoint {endpoint}")

        # Report event rate from the manifest files (cheap — reads just the key)
        events = []
        for p in self.file_paths:
            d = torch.load(p, map_location='cpu')
            events.append(d.get(endpoint, 0))
        print(f"[{endpoint}] Event rate: {sum(events)/len(events):.2%}")

    def _filter_by_glob(self, embeddings_dir, endpoint):
        """Runtime fallback — checks each file has valid survival keys."""
        valid = []
        for p in sorted(Path(embeddings_dir).glob("*.pt")):
            d  = torch.load(p, map_location='cpu')
            ev = d.get(endpoint)
            t  = d.get(f"{endpoint}_time")
            if ev is not None and t is not None and t > 0 and ev in (0, 1):
                valid.append(p)
        return valid

    def __len__(self):
        return len(self.file_paths)

    def _pad_or_trunc(self, emb, L):
        n, d = emb.shape
        if n == L:   return emb
        if n  > L:   return emb[:L]
        return torch.cat([emb, torch.zeros(L - n, d)], dim=0)

    def __getitem__(self, idx):
        data     = torch.load(self.file_paths[idx], map_location='cpu')
        cls_emb  = data.get('cls',  None) if self.use_cls  else None
        mean_emb = data.get('mean', None) if self.use_mean else None

        if cls_emb  is not None: cls_emb  = self._pad_or_trunc(cls_emb,  self.max_windows)
        if mean_emb is not None: mean_emb = self._pad_or_trunc(mean_emb, self.max_windows)

        item = {
            'event'     : torch.tensor(data[self.endpoint],            dtype=torch.float32),
            'time'      : torch.tensor(data[f'{self.endpoint}_time'],  dtype=torch.float32),
            'sample_id' : str(data.get('sample_id', '')),
            'cancer_type': str(data.get('primary_disease', 'unknown')),
        }
        if cls_emb  is not None: item['cls']  = cls_emb
        if mean_emb is not None: item['mean'] = mean_emb
        return item


def survival_collate_fn_pred(batch):
    out = {}
    for k in batch[0].keys():
        if k in ('cls', 'mean'):
            out[k] = torch.stack([b[k] for b in batch])
        elif k in ('sample_id', 'cancer_type'):  
            out[k] = [b[k] for b in batch]
        else:
            out[k] = torch.stack([b[k] for b in batch])
    return out