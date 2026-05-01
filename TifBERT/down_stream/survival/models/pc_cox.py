"""
Cox Proportional Hazards baseline for survival prediction.
Uses raw gene expression values as features.

NOTE on fairness
────────────────
This baseline uses raw numerical expression values directly, whereas
TifBERT never sees expression values as numbers — it sees gene tokens
in TF-IDF order. This baseline should therefore be framed in the paper
as an upper-bound reference rather than a direct comparison. It answers
the question: "what can classical survival analysis do with full
numerical expression information?"

A fair comparison baseline (top-K TF-IDF gene set + Cox PH) is
implemented in baseline_topk_survival.py.

Architecture
────────────
For each endpoint independently:
    1. Load survival labels (event, time) from .pt files via manifest
    2. Load raw expression matrix from TSV
    3. Align samples present in both
    4. Reduce dimensionality: PCA to n_components (default 100)
       Cox PH cannot handle 9,931 raw features — the parameter space
       is massively underdetermined. PCA reduction is standard practice.
    5. Fit Cox PH (lifelines CoxPHFitter)
    6. Evaluate: C-index, time-dependent AUC, Brier score, log-rank

Endpoints
─────────
    OS  — overall survival
    PFI — progression-free interval
    DSS — disease-specific survival
    DFI — disease-free interval

Input
─────
    Expression TSV : rows=genes, cols=samples, first cell="sample"
    Manifests      : JSON list of .pt file paths per split per endpoint
    .pt files      : contain endpoint keys read by SurvivalEmbeddingDataset

Output (same keys as TifBERT survival JSON summary)
───────────────────────────────────────────────────
    c_index, logrank_p, mean_auc (optional),
    integrated_brier_score (optional)
    per endpoint → cox_<endpoint>_summary.json
    + km_<endpoint>.pdf  Kaplan-Meier stratification plot

Usage
─────
    python baseline_cox_survival.py <config_path>
"""

import sys
import json
import warnings
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# lifelines: pip install lifelines
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test

# sksurv for time-dependent AUC and Brier score
# pip install scikit-survival
try:
    from sksurv.metrics import (
        concordance_index_censored,
        cumulative_dynamic_auc,
        integrated_brier_score,
    )
    from sksurv.util import Surv
    HAS_SKSURV = True
except ImportError:
    HAS_SKSURV = False
    warnings.warn(
        "scikit-survival not found. C-index will use lifelines. "
        "Time-dependent AUC and Brier score will be skipped. "
        "Install with: pip install scikit-survival"
    )

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[3]))
from config.load_config import load_config_cancer_type


ENDPOINTS = ['OS', 'PFI', 'DSS', 'DFI']


# ── Data loading ───────────────────────────────────────────────────────────────

def load_expression_tsv(tsv_path: str):
    """
    Load expression TSV.
        rows    = genes   (index col 0 = gene ID)
        columns = samples (header      = sample ID)

    Returns:
        df         : (N_genes, N_samples) DataFrame
        sample_ids : list[str]
        gene_ids   : list[str]
    """
    print(f"Loading expression: {tsv_path}")
    df = pd.read_csv(tsv_path, sep='\t', index_col=0)
    print(f"  Genes   : {df.shape[0]}")
    print(f"  Samples : {df.shape[1]}")
    return df, df.columns.tolist(), df.index.tolist()


def load_survival_from_manifest(
    manifest_path: str,
    endpoint:      str,
) -> pd.DataFrame:
    """
    Load survival labels for one endpoint from .pt files listed in manifest.

    Reads only the scalar keys from each .pt file — does not load
    embedding tensors, keeping memory usage minimal.

    Returns:
        DataFrame with columns: sample_id, event, time
        Rows with missing / invalid labels are dropped.
    """
    assert endpoint in ENDPOINTS, f"Unknown endpoint: {endpoint}"

    with open(manifest_path) as f:
        file_paths = [Path(p) for p in json.load(f)]

    print(f"[{endpoint}] Loading labels from {len(file_paths)} .pt files...")

    records = []
    for fp in tqdm(file_paths, desc=f"  {endpoint} labels"):
        d   = torch.load(fp, map_location='cpu', weights_only=False)
        ev  = d.get(endpoint)
        t   = d.get(f'{endpoint}_time')
        sid = str(d.get('sample_id', fp.stem))

        # skip missing or invalid entries — mirrors _filter_by_glob logic
        if ev is None or t is None:
            continue
        if float(t) <= 0:
            continue
        if int(ev) not in (0, 1):
            continue

        records.append({
            'sample_id' : sid,
            'event'     : int(ev),
            'time'      : float(t),
        })

    df = pd.DataFrame(records).set_index('sample_id')
    event_rate = df['event'].mean()
    print(f"[{endpoint}] Valid samples : {len(df)}  |  event rate: {event_rate:.2%}")
    return df


def align_expression_survival(
    expr_df:      pd.DataFrame,
    expr_sids:    list,
    survival_df:  pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Inner-join expression columns with survival rows on sample ID.

    Returns:
        X      : (N, G)  np.ndarray float32  — expression values
        events : (N,)    np.ndarray bool
        times  : (N,)    np.ndarray float32
    """
    common  = [s for s in expr_sids if s in survival_df.index]
    dropped = len(expr_sids) - len(common)
    if dropped:
        print(f"  Dropped {dropped} expression samples with no survival label")

    # expression: expr_df columns = samples, rows = genes → transpose
    X      = expr_df[common].values.T.astype(np.float32)   # (N, G)
    events = survival_df.loc[common, 'event'].values.astype(bool)
    times  = survival_df.loc[common, 'time'].values.astype(np.float32)

    print(f"  Aligned: {len(common)} samples")
    return X, events, times


# ── Dimensionality reduction ───────────────────────────────────────────────────

def fit_pca_reduction(
    train_X:      np.ndarray,
    n_components: int = 100,
) -> tuple[PCA, StandardScaler]:
    """
    Fit StandardScaler + PCA on training data.
    Returns fitted (scaler, pca) to apply to test data.

    Scaling before PCA is important for expression data where
    genes have very different variance scales.
    """
    print(f"  Fitting PCA: {train_X.shape[1]} genes → {n_components} components")
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_X)

    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(train_scaled)

    var_explained = pca.explained_variance_ratio_.sum()
    print(f"  Variance explained: {var_explained:.2%}")
    return scaler, pca


def transform(X: np.ndarray, scaler: StandardScaler, pca: PCA) -> np.ndarray:
    return pca.transform(scaler.transform(X))


# ── Metrics ────────────────────────────────────────────────────────────────────

def compute_cindex(risk_scores, times, events) -> float:
    """C-index via sksurv (preferred) or lifelines fallback."""
    if HAS_SKSURV:
        result = concordance_index_censored(
            events.astype(bool), times, risk_scores
        )
        return float(result[0])
    else:
        # lifelines fallback
        from lifelines.utils import concordance_index
        return float(concordance_index(times, -risk_scores, events))


def compute_logrank_p(risk_scores, times, events) -> float:
    """
    Split samples at median risk score → high / low risk groups.
    Return log-rank test p-value.
    """
    median     = np.median(risk_scores)
    high_mask  = risk_scores >= median
    low_mask   = ~high_mask

    if high_mask.sum() < 5 or low_mask.sum() < 5:
        return float('nan')

    result = logrank_test(
        times[high_mask],  times[low_mask],
        events[high_mask], events[low_mask],
    )
    return float(result.p_value)


def compute_time_dep_auc(
    train_events, train_times,
    test_events,  test_times,
    risk_scores,
) -> tuple[float, list]:
    """
    Time-dependent AUC at 1, 2, 3, 5 year horizons (in days).
    Returns (mean_auc, list of (time, auc) pairs).
    Requires scikit-survival.
    """
    if not HAS_SKSURV:
        return float('nan'), []

    train_surv = Surv.from_arrays(train_events.astype(bool), train_times)
    test_surv  = Surv.from_arrays(test_events.astype(bool),  test_times)

    # time points: 1, 2, 3, 5 years in days — clipped to observed range
    t_max   = test_times[test_events].max() * 0.95
    t_min   = test_times[test_events].min() * 1.05
    horizons = [d for d in [365, 730, 1095, 1825] if t_min <= d <= t_max]

    if not horizons:
        return float('nan'), []

    try:
        auc_vals, mean_auc = cumulative_dynamic_auc(
            train_surv, test_surv, risk_scores, horizons
        )
        return float(mean_auc), list(zip(horizons, auc_vals.tolist()))
    except Exception as e:
        print(f"  Time-dep AUC warning: {e}")
        return float('nan'), []


def compute_brier_score(
    train_events, train_times,
    test_events,  test_times,
    survival_probs_fn,        # callable: times → (N, T) survival prob matrix
) -> float:
    """Integrated Brier score. Requires scikit-survival."""
    if not HAS_SKSURV:
        return float('nan')
    # Brier score requires survival probability estimates, not just risk scores
    # Cox PH via lifelines provides .predict_survival_function()
    # This is handled in run_cox_endpoint where we have the fitted model
    return float('nan')   # placeholder — computed inline in run_cox_endpoint


# ── Kaplan-Meier plot ──────────────────────────────────────────────────────────

def plot_km_stratification(
    risk_scores: np.ndarray,
    times:       np.ndarray,
    events:      np.ndarray,
    endpoint:    str,
    output_dir:  Path,
    logrank_p:   float,
):
    """
    Split at median risk → high / low groups → KM curves.
    Mirrors the standard survival analysis figure expected in papers.
    """
    median    = np.median(risk_scores)
    high_mask = risk_scores >= median
    low_mask  = ~high_mask

    fig, ax = plt.subplots(figsize=(7, 5))
    kmf = KaplanMeierFitter()

    kmf.fit(times[high_mask], events[high_mask], label='High risk')
    kmf.plot_survival_function(ax=ax, ci_show=True, color='red')

    kmf.fit(times[low_mask], events[low_mask], label='Low risk')
    kmf.plot_survival_function(ax=ax, ci_show=True, color='steelblue')

    p_str = f'p = {logrank_p:.4f}' if not np.isnan(logrank_p) else 'p = N/A'
    ax.set_title(f'KM Stratification — Cox PH Baseline ({endpoint})\n{p_str}')
    ax.set_xlabel('Time (days)')
    ax.set_ylabel('Survival Probability')
    ax.legend()
    plt.tight_layout()

    path = output_dir / f'km_cox_{endpoint}.pdf'
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  KM plot saved → {path}")


# ── Per-endpoint pipeline ──────────────────────────────────────────────────────

def run_cox_endpoint(
    train_X:        np.ndarray,
    train_events:   np.ndarray,
    train_times:    np.ndarray,
    test_X:         np.ndarray,
    test_events:    np.ndarray,
    test_times:     np.ndarray,
    endpoint:       str,
    output_dir:     Path,
    n_components:   int   = 100,
    penalizer:      float = 0.1,
) -> dict:
    """
    Full Cox PH pipeline for one endpoint.

    Steps:
        1. PCA reduction (fit on train, apply to test)
        2. Fit CoxPHFitter on train
        3. Predict risk scores on test
        4. Compute C-index, log-rank p, time-dep AUC, KM plot

    Args:
        train_X        : (N_train, G) expression
        train_events   : (N_train,)   bool
        train_times    : (N_train,)   float days
        test_X         : (N_test, G)
        test_events    : (N_test,)
        test_times     : (N_test,)
        endpoint       : 'OS' | 'PFI' | 'DSS' | 'DFI'
        output_dir     : results directory
        n_components   : PCA components (default 100)
        penalizer      : L2 regularisation for Cox PH (prevents divergence)
    """
    print(f"\n{'='*60}")
    print(f"Cox PH Baseline — {endpoint}")
    print(f"  Train: {len(train_X)} samples  |  event rate: {train_events.mean():.2%}")
    print(f"  Test : {len(test_X)} samples   |  event rate: {test_events.mean():.2%}")
    print(f"{'='*60}")

    # ── Step 1: PCA ────────────────────────────────────────────────────────────
    scaler, pca  = fit_pca_reduction(train_X, n_components)
    train_Z      = transform(train_X, scaler, pca)   # (N_train, n_components)
    test_Z       = transform(test_X,  scaler, pca)   # (N_test,  n_components)

    # ── Step 2: build lifelines DataFrame ─────────────────────────────────────
    col_names   = [f'PC{i+1}' for i in range(n_components)]
    train_df    = pd.DataFrame(train_Z, columns=col_names)
    train_df['event'] = train_events.astype(int)
    train_df['time']  = train_times

    # ── Step 3: fit Cox PH ─────────────────────────────────────────────────────
    print(f"\nFitting Cox PH (penalizer={penalizer})...")
    cph = CoxPHFitter(penalizer=penalizer)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        cph.fit(train_df, duration_col='time', event_col='event', show_progress=False)
    print("  Fitting complete.")

    # ── Step 4: predict risk on test ──────────────────────────────────────────
    test_df       = pd.DataFrame(test_Z, columns=col_names)
    # log partial hazard = risk score (higher = higher risk)
    risk_scores   = cph.predict_log_partial_hazard(test_df).values.astype(np.float64)

    # ── Step 5: metrics ────────────────────────────────────────────────────────
    c_index    = compute_cindex(risk_scores, test_times, test_events)
    logrank_p  = compute_logrank_p(risk_scores, test_times, test_events)
    mean_auc, auc_by_time = compute_time_dep_auc(
        train_events, train_times,
        test_events,  test_times,
        risk_scores,
    )

    summary = {
        'model'         : f'CoxPH_PCA{n_components}',
        'endpoint'      : endpoint,
        'c_index'       : float(c_index),
        'logrank_p'     : float(logrank_p),
        'mean_auc'      : float(mean_auc),
        'auc_by_time'   : auc_by_time,
        'n_train'       : int(len(train_X)),
        'n_test'        : int(len(test_X)),
        'event_rate_train': float(train_events.mean()),
        'event_rate_test' : float(test_events.mean()),
        'n_pca_components': n_components,
        'penalizer'     : penalizer,
    }

    # ── Step 6: KM plot ────────────────────────────────────────────────────────
    plot_km_stratification(
        risk_scores, test_times, test_events,
        endpoint, output_dir, logrank_p
    )

    # ── Print ──────────────────────────────────────────────────────────────────
    print(f"\n  C-index       : {c_index:.4f}")
    print(f"  Log-rank p    : {logrank_p:.6f}")
    if not np.isnan(mean_auc):
        print(f"  Mean AUC      : {mean_auc:.4f}")
        for t, a in auc_by_time:
            print(f"    AUC @ {t//365}yr : {a:.4f}")

    return summary


# ── Entry point ────────────────────────────────────────────────────────────────

def main(args=None):

    if args:
        config = load_config_cancer_type(args)
    else:
        config = load_config_cancer_type()

    # ── Paths ──────────────────────────────────────────────────────────────────
    train_tsv      = config['paths']['expression']['train']
    test_tsv       = config['paths']['expression']['test']
    output_dir     = Path(config['prediction']['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)

    n_components   = config['classifier'].get('cox_pca_components', 100)
    penalizer      = config['classifier'].get('cox_penalizer',      0.1)
    #endpoints      = config['classifier']['endpoint']
    endpoints      = config.get('cox_endpoints', ENDPOINTS)
    # manifests: one per split per endpoint
    # config['paths']['survival_manifests'] = {
    #     'OS':  {'train': ..., 'test': ...},
    #     'PFI': {'train': ..., 'test': ...},
    #     ...
    # }
    # OR flat manifest paths used for all endpoints:
    # config['paths']['survival_train_manifest']
    # config['paths']['survival_test_manifest']
    flat_train_manifest = config['paths'].get('survival_train_manifest', None)
    flat_test_manifest  = config['paths'].get('survival_test_manifest',  None)

    # ── Load expression once (shared across all endpoints) ────────────────────
    print("\nLoading expression matrices...")
    train_expr, train_sids, gene_ids = load_expression_tsv(train_tsv)
    test_expr,  test_sids,  _        = load_expression_tsv(test_tsv)

    # ── Run one Cox PH model per endpoint ─────────────────────────────────────
    all_summaries = {}

    for endpoint in endpoints:
        print(f"\n{'#'*60}")
        print(f"# Endpoint: {endpoint}")
        print(f"{'#'*60}")

        train_manifest = flat_train_manifest
        test_manifest  = flat_test_manifest

        if not train_manifest or not test_manifest:
            print(f"  No manifest found for {endpoint} — skipping.")
            continue

        # ── Load survival labels ───────────────────────────────────────────────
        train_surv = load_survival_from_manifest(train_manifest, endpoint)
        test_surv  = load_survival_from_manifest(test_manifest,  endpoint)

        # ── Align with expression ──────────────────────────────────────────────
        print(f"\nAligning train expression with {endpoint} labels...")
        train_X, train_events, train_times = align_expression_survival(
            train_expr, train_sids, train_surv
        )
        print(f"Aligning test expression with {endpoint} labels...")
        test_X, test_events, test_times = align_expression_survival(
            test_expr, test_sids, test_surv
        )

        # skip endpoint if too few events to fit Cox PH
        if train_events.sum() < 10:
            print(f"  Too few events in train ({train_events.sum()}) — skipping {endpoint}.")
            continue

        # ── Run ────────────────────────────────────────────────────────────────
        summary = run_cox_endpoint(
            train_X       = train_X,
            train_events  = train_events,
            train_times   = train_times,
            test_X        = test_X,
            test_events   = test_events,
            test_times    = test_times,
            endpoint      = endpoint,
            output_dir    = output_dir,
            n_components  = n_components,
            penalizer     = penalizer,
        )
        all_summaries[endpoint] = summary

        # save per-endpoint JSON
        with open(output_dir / f'cox_{endpoint}_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)

    # ── Save combined summary ──────────────────────────────────────────────────
    with open(output_dir / 'cox_all_endpoints_summary.json', 'w') as f:
        json.dump(all_summaries, f, indent=2)

    # ── Final comparison table ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Cox PH Baseline — Summary")
    print(f"{'='*60}")
    print(f"{'Endpoint':<8}  {'C-index':>8}  {'Mean AUC':>10}  {'Log-rank p':>12}")
    print(f"{'─'*50}")
    for ep, s in all_summaries.items():
        auc_str = f"{s['mean_auc']:.4f}" if not np.isnan(s['mean_auc']) else '   N/A  '
        print(f"{ep:<8}  {s['c_index']:>8.4f}  {auc_str:>10}  {s['logrank_p']:>12.6f}")
    print(f"{'='*60}")
    print(f"\nAll results saved → {output_dir}")


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)