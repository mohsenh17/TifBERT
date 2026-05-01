import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[3]))

import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm

from models.survival import create_survival_model
from train.dataset import SurvivalEmbeddingDatasetPred, survival_collate_fn_pred
from train.metrics import full_evaluation
from config.load_config import load_config_cancer_type


def predict(model, loader, device):
    """Run inference → (log_risks, times, events, sample_ids, cancer_types)."""
    model.eval()
    all_risks, all_times, all_events, all_ids, all_cancer_types = [], [], [], [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Predicting"):
            cls_emb  = batch.get('cls',  None)
            mean_emb = batch.get('mean', None)
            if cls_emb  is not None: cls_emb  = cls_emb.to(device)
            if mean_emb is not None: mean_emb = mean_emb.to(device)

            all_risks.append(model(cls_emb, mean_emb).cpu())
            all_times.append(batch['time'])
            all_events.append(batch['event'])
            all_ids.extend(batch['sample_id'])
            # cancer_type is optional — will be None if not stored in .pt
            ct = batch.get('cancer_type', [None] * len(batch['sample_id']))
            all_cancer_types.extend(ct)

    cancer_types = np.array(all_cancer_types)
    # If none of the .pt files had cancer_type, return None
    if all(ct is None for ct in cancer_types):
        cancer_types = None

    return (
        torch.cat(all_risks).numpy(),
        torch.cat(all_times).numpy(),
        torch.cat(all_events).numpy(),
        np.array(all_ids),
        cancer_types,
    )


def build_loader(embeddings_dir, manifest_path, endpoint, config, batch_size, num_workers):
    """Helper to build a DataLoader from a manifest — no CDR needed."""
    ds = SurvivalEmbeddingDatasetPred(
        embeddings_dir = embeddings_dir,
        endpoint       = endpoint,
        use_cls        = config.get('use_cls',      True),
        use_mean       = config.get('use_mean',     True),
        max_windows    = config.get('max_windows',  40),
        manifest_path  = manifest_path,
    )
    return DataLoader(
        ds,
        batch_size  = batch_size,
        shuffle     = False,
        collate_fn  = survival_collate_fn_pred,
        num_workers = num_workers,
        pin_memory  = torch.cuda.is_available(),
    )


def main(args=None):
    import pandas as pd

    if args:
        config = load_config_cancer_type(args)
    else:
        config = load_config_cancer_type()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    # ── Load checkpoint ────────────────────────────────────────────────────────
    ckpt     = torch.load(config['prediction']['checkpoint_path'], map_location=device, weights_only=False)
    ckpt_cfg = ckpt['config']
    saved_ci = ckpt.get('metrics', {}).get('val_cindex', 'N/A')
    print(f"Checkpoint  : epoch {ckpt['epoch']+1}  |  saved val C-index: {saved_ci}")

    # ── Build model ────────────────────────────────────────────────────────────
    model = create_survival_model(ckpt_cfg)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)

    # ── Resolve paths from config ──────────────────────────────────────────────
    endpoint       = config['classifier']['endpoint']
    test_dir       = config['paths']['embeddings']['test']
    train_dir      = config['paths']['embeddings'].get('train', None)
    output_dir     = config['prediction']['output_dir']
    batch_size     = config['classifier'].get('batch_size',  32)
    num_workers    = config['classifier'].get('num_workers',  4)
    test_manifest  = config['paths']['survival_test_manifest']
    train_manifest = config['paths']['survival_train_manifest']

    # ── Test set predictions ───────────────────────────────────────────────────
    test_loader = build_loader(
        test_dir, test_manifest, endpoint,
        ckpt_cfg, batch_size, num_workers
    )
    log_risks, times, events, sample_ids, cancer_types = predict(model, test_loader, device)

    # ── Train set (reference distribution for AUC / Brier) ────────────────────
    train_times = train_events = train_log_risks = None
    if train_dir and train_manifest:
        train_loader = build_loader(
            train_dir, train_manifest, endpoint,
            ckpt_cfg, batch_size, num_workers
        )
        train_log_risks, train_times, train_events, _, _ = predict(model, train_loader, device)

    # ── Full evaluation ────────────────────────────────────────────────────────
    summary = full_evaluation(
        log_risks    = log_risks,
        times        = times,
        events       = events,
        endpoint     = endpoint,
        output_dir   = output_dir,
        train_times  = train_times,
        train_events = train_events,
        train_log_risks = train_log_risks,
        cancer_types = cancer_types,
    )
    # ── Save predictions CSV ─────────────────────────────────────────────
    pred_df = pd.DataFrame({
        "sample_id": sample_ids,
        "time": times,
        "event": events,
        "log_risk": log_risks,
    })

    if cancer_types is not None:
        pred_df["cancer_type"] = cancer_types

    pred_path = Path(output_dir) / f"predictions_{endpoint}.csv"
    pred_df.to_csv(pred_path, index=False)

    print(f"✓ Predictions saved → {pred_path}")

    # ── Save JSON summary ──────────────────────────────────────────────────────
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f'summary_{endpoint}.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n✓ Evaluation complete → {output_dir}")
    print(f"  Endpoint               : {endpoint}")
    print(f"  Test samples           : {len(log_risks)}")
    print(f"  Event rate             : {events.mean():.2%}")
    print(f"  C-index                : {summary['c_index']:.4f}")
    print(f"  Log-rank p             : {summary['logrank_p']:.6f}")
    if 'mean_auc' in summary:
        print(f"  Mean time-dep AUC      : {summary['mean_auc']:.4f}")
    if 'integrated_brier_score' in summary:
        print(f"  Integrated Brier Score : {summary['integrated_brier_score']:.4f}")


if __name__ == '__main__':
    args = sys.argv[1:]
    main(args[0] if args else None)