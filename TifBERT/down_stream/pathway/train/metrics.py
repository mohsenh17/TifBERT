import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import pearsonr, spearmanr


# ── Per-sample metrics ─────────────────────────────────────────────────────────

def sample_wise_pearson(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """
    Pearson correlation between predicted and true pathway profiles per sample.

    Args:
        predictions : (N, P)
        targets     : (N, P)
    Returns:
        correlations : (N,)  — one value per sample
    """
    correlations = np.array([
        pearsonr(predictions[i], targets[i])[0]
        for i in range(len(predictions))
    ])
    return np.nan_to_num(correlations, nan=0.0)


def sample_wise_mae(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Mean absolute error per sample across all pathways. Returns (N,)."""
    return np.abs(predictions - targets).mean(axis=1)


def sample_wise_rmse(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """RMSE per sample across all pathways. Returns (N,)."""
    return np.sqrt(((predictions - targets) ** 2).mean(axis=1))


# ── Per-pathway metrics ────────────────────────────────────────────────────────

def pathway_wise_pearson(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """
    Pearson correlation between predicted and true scores per pathway across samples.

    Args:
        predictions : (N, P)
        targets     : (N, P)
    Returns:
        correlations : (P,) — one value per pathway
    """
    correlations = np.array([
        pearsonr(predictions[:, p], targets[:, p])[0]
        for p in range(predictions.shape[1])
    ])
    return np.nan_to_num(correlations, nan=0.0)


def pathway_wise_r2(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """
    R² (coefficient of determination) per pathway. Returns (P,).
    Low-variance pathways are clamped to avoid divide-by-zero.
    """
    ss_res = ((targets - predictions) ** 2).sum(axis=0)
    ss_tot = ((targets - targets.mean(axis=0)) ** 2).sum(axis=0)
    ss_tot = np.maximum(ss_tot, 1e-8)
    return 1.0 - ss_res / ss_tot


def pathway_wise_mae(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """MAE per pathway across samples. Returns (P,)."""
    return np.abs(predictions - targets).mean(axis=0)


# ── Supergroup-level aggregation ───────────────────────────────────────────────

def supergroup_metrics(
    pathway_correlations: np.ndarray,
    pathway_names:        list,
    supergroup_map:       dict,         # {pathway_name: supergroup_label}
) -> dict:
    """
    Aggregate pathway-wise Pearson correlations by biological supergroup.

    Returns:
        dict mapping supergroup_label → {mean, median, n, p10, p90}
    """
    from collections import defaultdict
    groups = defaultdict(list)

    for p, name in enumerate(pathway_names):
        label = supergroup_map.get(name, 'Unclassified')
        groups[label].append(pathway_correlations[p])

    summary = {}
    for label, vals in sorted(groups.items()):
        v = np.array(vals)
        summary[label] = {
            'n'      : int(len(v)),
            'mean'   : float(np.mean(v)),
            'median' : float(np.median(v)),
            'p10'    : float(np.percentile(v, 10)),
            'p90'    : float(np.percentile(v, 90)),
        }
    return summary


# ── Scalar validation metric (used during training) ───────────────────────────

def compute_mean_pearson(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Mean sample-wise Pearson correlation — primary validation metric.
    Higher is better. Analogous to C-index in survival training.
    """
    return float(sample_wise_pearson(predictions, targets).mean())


# ── Full evaluation (called at test time) ─────────────────────────────────────

def full_evaluation(
    predictions:   np.ndarray,          # (N, P)
    targets:       np.ndarray,          # (N, P)
    pathway_names: list,                # length P
    output_dir:    str,
    cancer_types:  np.ndarray = None,   # (N,) optional
    supergroup_map: dict      = None,   # optional {pathway → supergroup}
) -> dict:
    """
    Compute and save all evaluation metrics. Mirrors full_evaluation in survival.

    Returns:
        summary dict (also saved as JSON)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Sample-level ──────────────────────────────────────────────────────────
    s_pearson = sample_wise_pearson(predictions, targets)
    s_mae     = sample_wise_mae(predictions, targets)
    s_rmse    = sample_wise_rmse(predictions, targets)

    # ── Pathway-level ─────────────────────────────────────────────────────────
    p_pearson = pathway_wise_pearson(predictions, targets)
    p_r2      = pathway_wise_r2(predictions, targets)
    p_mae     = pathway_wise_mae(predictions, targets)

    summary = {
        # sample-level
        'mean_sample_pearson'   : float(s_pearson.mean()),
        'median_sample_pearson' : float(np.median(s_pearson)),
        'mean_sample_mae'       : float(s_mae.mean()),
        'mean_sample_rmse'      : float(s_rmse.mean()),
        # pathway-level
        'mean_pathway_pearson'  : float(p_pearson.mean()),
        'median_pathway_pearson': float(np.median(p_pearson)),
        'p10_pathway_pearson'   : float(np.percentile(p_pearson, 10)),
        'p90_pathway_pearson'   : float(np.percentile(p_pearson, 90)),
        'mean_pathway_r2'       : float(p_r2.mean()),
        'mean_pathway_mae'      : float(p_mae.mean()),
        'num_samples'           : int(len(predictions)),
        'num_pathways'          : int(len(pathway_names)),
    }

    # ── Supergroup breakdown ───────────────────────────────────────────────────
    if supergroup_map is not None:
        summary['supergroup_pearson'] = supergroup_metrics(
            p_pearson, pathway_names, supergroup_map
        )

    # ── Cancer-type breakdown ──────────────────────────────────────────────────
    if cancer_types is not None:
        ct_summary = {}
        for ct in np.unique(cancer_types):
            mask = cancer_types == ct
            if mask.sum() < 3:
                continue
            ct_summary[ct] = {
                'n'             : int(mask.sum()),
                'mean_pearson'  : float(s_pearson[mask].mean()),
                'mean_mae'      : float(s_mae[mask].mean()),
            }
        summary['cancer_type_pearson'] = ct_summary

    # ── Save JSON ──────────────────────────────────────────────────────────────
    with open(out / 'pathway_metrics.json', 'w') as f:
        json.dump(summary, f, indent=2)

    # ── Figures ───────────────────────────────────────────────────────────────
    _plot_sample_pearson_distribution(s_pearson, out)
    _plot_pathway_pearson_distribution(p_pearson, out)

    if supergroup_map is not None and 'supergroup_pearson' in summary:
        _plot_supergroup_barplot(summary['supergroup_pearson'], out)

    return summary


# ── Plotting helpers ───────────────────────────────────────────────────────────

def _plot_sample_pearson_distribution(correlations: np.ndarray, out: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(correlations, bins=40, color='steelblue', edgecolor='white', linewidth=0.5)
    ax.axvline(correlations.mean(), color='red', linestyle='--',
               label=f'Mean = {correlations.mean():.3f}')
    ax.set_xlabel('Sample-wise Pearson Correlation')
    ax.set_ylabel('Count')
    ax.set_title('Distribution of Per-Sample Pathway Prediction Correlation')
    ax.legend()
    plt.tight_layout()
    fig.savefig(out / 'sample_pearson_distribution.pdf', dpi=150)
    plt.close(fig)


def _plot_pathway_pearson_distribution(correlations: np.ndarray, out: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(correlations, bins=40, color='darkorange', edgecolor='white', linewidth=0.5)
    ax.axvline(correlations.mean(), color='red', linestyle='--',
               label=f'Mean = {correlations.mean():.3f}')
    ax.set_xlabel('Pathway-wise Pearson Correlation')
    ax.set_ylabel('Count')
    ax.set_title('Distribution of Per-Pathway Prediction Correlation Across Samples')
    ax.legend()
    plt.tight_layout()
    fig.savefig(out / 'pathway_pearson_distribution.pdf', dpi=150)
    plt.close(fig)


def _plot_supergroup_barplot(supergroup_summary: dict, out: Path):
    labels = list(supergroup_summary.keys())
    means  = [supergroup_summary[l]['mean']   for l in labels]
    p10s   = [supergroup_summary[l]['p10']    for l in labels]
    p90s   = [supergroup_summary[l]['p90']    for l in labels]
    ns     = [supergroup_summary[l]['n']      for l in labels]

    # sort by mean descending
    order  = np.argsort(means)[::-1]
    labels = [labels[i] for i in order]
    means  = [means[i]  for i in order]
    p10s   = [p10s[i]   for i in order]
    p90s   = [p90s[i]   for i in order]
    ns     = [ns[i]     for i in order]

    yerr_low  = np.array(means) - np.array(p10s)
    yerr_high = np.array(p90s)  - np.array(means)

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=[yerr_low, yerr_high],
                  color='steelblue', capsize=4, edgecolor='white')

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{l}\n(n={n})" for l, n in zip(labels, ns)],
        rotation=35, ha='right', fontsize=8
    )
    ax.set_ylabel('Mean Pearson Correlation')
    ax.set_title('Pathway Prediction Performance by Biological Supergroup\n'
                 '(error bars = 10th–90th percentile)')
    ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
    plt.tight_layout()
    fig.savefig(out / 'supergroup_pearson_barplot.pdf', dpi=150)
    plt.close(fig)
