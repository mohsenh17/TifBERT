import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from pathlib import Path


class PathwayEmbeddingDataset(Dataset):
    """
    Dataset for pathway activity regression.

    Each sample is a .pt file (same format as survival) containing:
        'cls'   : (W, D) tensor  — CLS token embeddings per window
        'mean'  : (W, D) tensor  — mean-pooled embeddings per window

    Pathway targets are loaded from a pre-built targets file:
        targets_path : path to a .pt file containing a dict
            {
              'sample_ids' : list[str]              — N sample IDs
              'pathways'   : list[str]              — P pathway names
              'scores'     : torch.FloatTensor      — (N, P) ssGSEA scores
                             (already z-scored across samples per pathway)
            }

    Only samples present in BOTH the manifest AND the targets file are kept.
    """

    def __init__(
        self,
        embeddings_dir: str,
        targets_path:   str,
        use_cls:        bool = True,
        use_mean:       bool = True,
        max_windows:    int  = 40,
        manifest_path:  str  = None,
    ):
        self.use_cls      = use_cls
        self.use_mean     = use_mean
        self.max_windows  = max_windows

        # ── Load pathway targets ───────────────────────────────────────────────
        targets = torch.load(targets_path, map_location='cpu')
        self.pathway_names = targets['pathways']           # list[str], length P
        self.num_pathways  = len(self.pathway_names)

        # Build sample_id → row index for fast lookup
        target_ids   = targets['sample_ids']               # list[str], length N
        target_scores = targets['scores']                  # (N, P) FloatTensor
        self.target_map = {sid: target_scores[i] for i, sid in enumerate(target_ids)}

        # ── Load file list from manifest or glob ───────────────────────────────
        if manifest_path and Path(manifest_path).exists():
            with open(manifest_path) as f:
                candidate_paths = [Path(p) for p in json.load(f)]
            print(f"Loaded {len(candidate_paths)} candidates from manifest")
        else:
            print("Warning: no manifest — falling back to glob")
            candidate_paths = sorted(Path(embeddings_dir).glob("*.pt"))

        # ── Keep only samples that have pathway targets ────────────────────────
        self.file_paths = []
        self.sample_ids = []
        missing = 0

        for p in candidate_paths:
            # derive sample_id from filename (strip .pt suffix)
            sid = p.stem
            if sid in self.target_map:
                self.file_paths.append(p)
                self.sample_ids.append(sid)
            else:
                missing += 1

        print(f"Matched  : {len(self.file_paths)} samples with pathway targets")
        print(f"Dropped  : {missing} samples (no pathway target found)")
        print(f"Pathways : {self.num_pathways}")

        if not self.file_paths:
            raise ValueError("No samples matched between embeddings and pathway targets.")

    def __len__(self):
        return len(self.file_paths)

    def _pad_or_trunc(self, emb: torch.Tensor, L: int) -> torch.Tensor:
        n, d = emb.shape
        if n == L: return emb
        if n  > L: return emb[:L]
        return torch.cat([emb, torch.zeros(L - n, d)], dim=0)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        sid  = self.sample_ids[idx]
        data = torch.load(path, map_location='cpu')

        cls_emb  = data.get('cls',  None) if self.use_cls  else None
        mean_emb = data.get('mean', None) if self.use_mean else None

        if cls_emb  is not None: cls_emb  = self._pad_or_trunc(cls_emb,  self.max_windows)
        if mean_emb is not None: mean_emb = self._pad_or_trunc(mean_emb, self.max_windows)

        item = {
            'target'    : self.target_map[sid],          # (P,) FloatTensor
            'sample_id' : sid,
            'cancer_type': str(data.get('primary_disease', 'unknown')),
        }
        if cls_emb  is not None: item['cls']  = cls_emb
        if mean_emb is not None: item['mean'] = mean_emb
        return item


class PathwayEmbeddingDatasetPred(Dataset):
    """
    Prediction-time dataset — does NOT require pathway targets.
    Used during inference to run the model on any set of .pt embedding files.
    """

    def __init__(
        self,
        embeddings_dir: str,
        use_cls:        bool = True,
        use_mean:       bool = True,
        max_windows:    int  = 40,
        manifest_path:  str  = None,
    ):
        self.use_cls     = use_cls
        self.use_mean    = use_mean
        self.max_windows = max_windows

        if manifest_path and Path(manifest_path).exists():
            with open(manifest_path) as f:
                self.file_paths = [Path(p) for p in json.load(f)]
            print(f"Loaded {len(self.file_paths)} samples from manifest")
        else:
            print("Warning: no manifest — falling back to glob")
            self.file_paths = sorted(Path(embeddings_dir).glob("*.pt"))

        if not self.file_paths:
            raise ValueError(f"No embedding files found in {embeddings_dir}")

    def __len__(self):
        return len(self.file_paths)

    def _pad_or_trunc(self, emb, L):
        n, d = emb.shape
        if n == L: return emb
        if n  > L: return emb[:L]
        return torch.cat([emb, torch.zeros(L - n, d)], dim=0)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        data = torch.load(path, map_location='cpu')

        cls_emb  = data.get('cls',  None) if self.use_cls  else None
        mean_emb = data.get('mean', None) if self.use_mean else None

        if cls_emb  is not None: cls_emb  = self._pad_or_trunc(cls_emb,  self.max_windows)
        if mean_emb is not None: mean_emb = self._pad_or_trunc(mean_emb, self.max_windows)

        item = {
            'sample_id'  : path.stem,
            'cancer_type': str(data.get('primary_disease', 'unknown')),
        }
        if cls_emb  is not None: item['cls']  = cls_emb
        if mean_emb is not None: item['mean'] = mean_emb
        return item


def pathway_collate_fn(batch):
    """Collate for training — stacks tensors, keeps lists as lists."""
    out = {}
    for k in batch[0].keys():
        if k in ('cls', 'mean', 'target'):
            out[k] = torch.stack([b[k] for b in batch])
        elif k in ('sample_id', 'cancer_type'):
            out[k] = [b[k] for b in batch]
        else:
            out[k] = torch.stack([b[k] for b in batch])
    return out


def pathway_collate_fn_pred(batch):
    """Collate for inference — no target field."""
    out = {}
    for k in batch[0].keys():
        if k in ('cls', 'mean'):
            out[k] = torch.stack([b[k] for b in batch])
        elif k in ('sample_id', 'cancer_type'):
            out[k] = [b[k] for b in batch]
        else:
            out[k] = torch.stack([b[k] for b in batch])
    return out


# ── Helper: build the targets .pt file from your ssGSEA CSV ───────────────────

def build_targets_file(
    ssgsea_csv:   str,
    output_path:  str,
    zscore:       bool = True,
):
    """
    Convert the raw ssGSEA CSV (samples × pathways) into a .pt targets file.

    Args:
        ssgsea_csv  : path to CSV with rows=samples, cols=pathways
                      First column is assumed to be the sample ID.
        output_path : where to save the .pt file
        zscore      : if True, z-score each pathway across samples
                      (recommended — equalises variance across pathways)

    Output .pt structure:
        {
          'sample_ids' : list[str]         — N sample IDs
          'pathways'   : list[str]         — P pathway names
          'scores'     : FloatTensor(N, P) — (z-scored) ssGSEA scores
        }
    """
    df = pd.read_csv(ssgsea_csv, index_col=0)   # rows=samples, cols=pathways
    df = df.fillna(0.0)

    sample_ids    = df.index.tolist()
    pathway_names = df.columns.tolist()
    scores        = torch.tensor(df.values, dtype=torch.float32)   # (N, P)

    if zscore:
        mean = scores.mean(dim=0, keepdim=True)   # (1, P)
        std  = scores.std(dim=0,  keepdim=True).clamp(min=1e-8)
        scores = (scores - mean) / std
        print(f"Z-scored pathway scores: mean≈0, std≈1 per pathway")

    out = {
        'sample_ids' : sample_ids,
        'pathways'   : pathway_names,
        'scores'     : scores,
    }
    torch.save(out, output_path)
    print(f"Saved targets → {output_path}")
    print(f"  Samples  : {len(sample_ids)}")
    print(f"  Pathways : {len(pathway_names)}")
    return out


if __name__ == '__main__':
    # Quick test — build targets from a CSV
    import sys
    if len(sys.argv) == 3:
        build_targets_file(sys.argv[1], sys.argv[2], zscore=True)
    else:
        print("Usage: python dataset.py <ssgsea_csv> <output_targets.pt>")
