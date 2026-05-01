import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[3]))

import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.pathway import create_pathway_model
from train.dataset import PathwayEmbeddingDataset, pathway_collate_fn
from train.metrics import full_evaluation
from config.load_config import load_config_cancer_type


def predict(model, loader, device):
    """
    Run inference over a DataLoader.

    Returns:
        predictions  : (N, P)   np.ndarray — predicted ssGSEA scores
        targets      : (N, P)   np.ndarray — true ssGSEA scores
        sample_ids   : (N,)     np.ndarray
        cancer_types : (N,)     np.ndarray or None
    """
    model.eval()
    all_preds, all_targets, all_ids, all_cancer_types = [], [], [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Predicting"):
            cls_emb  = batch.get('cls',  None)
            mean_emb = batch.get('mean', None)
            targets  = batch['target']

            if cls_emb  is not None: cls_emb  = cls_emb.to(device)
            if mean_emb is not None: mean_emb = mean_emb.to(device)

            preds = model(cls_emb, mean_emb).cpu().numpy()   # (B, P)

            all_preds.append(preds)
            all_targets.append(targets.numpy())
            all_ids.extend(batch['sample_id'])
            ct = batch.get('cancer_type', [None] * len(batch['sample_id']))
            all_cancer_types.extend(ct)

    cancer_types = np.array(all_cancer_types)
    if all(ct is None for ct in cancer_types):
        cancer_types = None

    return (
        np.concatenate(all_preds,   axis=0),   # (N, P)
        np.concatenate(all_targets, axis=0),   # (N, P)
        np.array(all_ids),
        cancer_types,
    )


def build_loader(embeddings_dir, targets_path, manifest_path, config, batch_size, num_workers):
    """Build a DataLoader for evaluation — mirrors build_loader in survival predict.py."""
    ds = PathwayEmbeddingDataset(
        embeddings_dir = embeddings_dir,
        targets_path   = targets_path,
        use_cls        = config.get('use_cls',      True),
        use_mean       = config.get('use_mean',     True),
        max_windows    = config.get('max_windows',  40),
        manifest_path  = manifest_path,
    )
    return DataLoader(
        ds,
        batch_size  = batch_size,
        shuffle     = False,
        collate_fn  = pathway_collate_fn,
        num_workers = num_workers,
        pin_memory  = torch.cuda.is_available(),
    ), ds.pathway_names


def main(args=None):

    if args:
        config = load_config_cancer_type(args)
    else:
        config = load_config_cancer_type()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    # ── Load checkpoint ────────────────────────────────────────────────────────
    ckpt     = torch.load(config['prediction']['checkpoint_path'],
                          map_location=device, weights_only=False)
    ckpt_cfg = ckpt['config']
    saved_pearson = ckpt.get('metrics', {}).get('val_pearson', 'N/A')
    print(f"Checkpoint  : epoch {ckpt['epoch']+1}  |  saved val Pearson: {saved_pearson}")

    # ── Build model ────────────────────────────────────────────────────────────
    model = create_pathway_model(ckpt_cfg)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)

    # ── Resolve paths ──────────────────────────────────────────────────────────
    test_dir      = config['paths']['embeddings']['test']
    targets_path  = config['paths']['pathway_targets']
    output_dir    = config['prediction']['output_dir']
    batch_size    = config['classifier'].get('batch_size',  32)
    num_workers   = config['classifier'].get('num_workers',  4)
    test_manifest = config['paths'].get('pathway_test_manifest', None)

    # Optional: supergroup mapping CSV  {pathway_name, supergroup}
    supergroup_map = None
    supergroup_csv = config['paths'].get('supergroup_map_csv', None)
    if supergroup_csv and Path(supergroup_csv).exists():
        import pandas as pd
        sg_df = pd.read_csv(supergroup_csv)
        supergroup_map = dict(zip(sg_df['pathway'], sg_df['supergroup']))
        print(f"Loaded supergroup map: {len(supergroup_map)} pathways → "
              f"{len(set(supergroup_map.values()))} groups")

    # ── Build test loader ──────────────────────────────────────────────────────
    test_loader, pathway_names = build_loader(
        test_dir, targets_path, test_manifest,
        ckpt_cfg, batch_size, num_workers
    )

    # ── Run inference ──────────────────────────────────────────────────────────
    predictions, targets, sample_ids, cancer_types = predict(model, test_loader, device)

    # ── Full evaluation ────────────────────────────────────────────────────────
    summary = full_evaluation(
        predictions    = predictions,
        targets        = targets,
        pathway_names  = pathway_names,
        output_dir     = output_dir,
        cancer_types   = cancer_types,
        supergroup_map = supergroup_map,
    )

    # ── Save predictions matrix ────────────────────────────────────────────────
    # Useful for downstream analyses (e.g. Framing B classifier)
    out = Path(output_dir)
    np.save(out / 'predictions.npy', predictions)
    np.save(out / 'targets.npy',     targets)
    np.save(out / 'sample_ids.npy',  sample_ids)

    # ── Save JSON summary ──────────────────────────────────────────────────────
    with open(out / 'summary_pathway.json', 'w') as f:
        json.dump(summary, f, indent=2)

    # ── Print summary ──────────────────────────────────────────────────────────
    print(f"\n✓ Evaluation complete → {output_dir}")
    print(f"  Test samples              : {len(predictions)}")
    print(f"  Pathways                  : {len(pathway_names)}")
    print(f"  Mean sample-wise Pearson  : {summary['mean_sample_pearson']:.4f}")
    print(f"  Median sample-wise Pearson: {summary['median_sample_pearson']:.4f}")
    print(f"  Mean pathway-wise Pearson : {summary['mean_pathway_pearson']:.4f}")
    print(f"  Mean pathway R²           : {summary['mean_pathway_r2']:.4f}")
    print(f"  Mean sample MAE           : {summary['mean_sample_mae']:.4f}")

    if 'supergroup_pearson' in summary:
        print(f"\n  Supergroup breakdown:")
        for sg, v in sorted(summary['supergroup_pearson'].items(),
                             key=lambda x: -x[1]['mean']):
            print(f"    {sg:<40s}  n={v['n']:>4d}  "
                  f"mean={v['mean']:.3f}  "
                  f"[{v['p10']:.3f} – {v['p90']:.3f}]")


if __name__ == '__main__':
    args = sys.argv[1:]
    main(args[0] if args else None)
