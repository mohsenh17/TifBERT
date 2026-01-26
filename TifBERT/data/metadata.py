import torch
import os
import glob
import pandas as pd
from pathlib import Path

def add_cancer_type_from_tsv(pt_dir: str, tsv_file: str):
    """
    Add 'cancer_type' (int) to each .pt file in a directory,
    using sample -> _primary_disease_numeric mapping from a TSV file.

    Args:
        pt_dir (str): Directory containing .pt files
        tsv_file (str): Path to TSV file with columns ['sample', '_primary_disease_numeric']
    """
    # Load mapping
    df = pd.read_csv(tsv_file, sep="\t")
    sample2type = dict(zip(df["sample"], df["_primary_disease_numeric"]))

    # Iterate through pt files
    for pt_path in glob.glob(os.path.join(pt_dir, "*.pt")):
        stem = Path(pt_path).stem
        
        cancer_type = int(sample2type[stem])

        # Load, modify, save
        data = torch.load(pt_path)
        data["cancer_type"] = cancer_type

        torch.save(data, pt_path)

def add_cancer_type_to_embeddings(pt_file: str, tsv_file: str):
    """
    Add 'cancer_type' (int) to a .pt file containing embeddings,
    using sample -> _primary_disease_numeric mapping from a TSV file.

    Args:
        pt_file (str): Path to .pt file with embeddings
        tsv_file (str): Path to TSV file with columns ['sample', '_primary_disease_numeric']
    """
    # Load mapping
    df = pd.read_csv(tsv_file, sep= '\t')
    sample2type = dict(zip(df["sample"], df["_primary_disease_numeric"]))
    samples = torch.load(pt_file)
    new_samples = {}
    for sample_id, emb in samples.items():
        cancer_type = int(sample2type[sample_id])
        new_samples[sample_id] = {'embedding': torch.stack(emb), 'cancer_type': cancer_type}
    
    torch.save(new_samples, pt_file)
