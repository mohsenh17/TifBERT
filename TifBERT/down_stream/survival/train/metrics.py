"""
Survival analysis metrics.
Requires:  pip install lifelines scikit-survival matplotlib seaborn
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index

# scikit-survival for time-dependent AUC and Brier score
try:
    from sksurv.metrics import (
        concordance_index_censored,
        cumulative_dynamic_auc,
        integrated_brier_score,
    )
    from sksurv.nonparametric import kaplan_meier_estimator
    HAS_SKSURV = True
except ImportError:
    HAS_SKSURV = False
    print("Warning: scikit-survival not found. Install with: pip install scikit-survival")


def compute_cindex(log_risks: np.ndarray, times: np.ndarray, events: np.ndarray) -> float:
    """
    C-index (concordance index) via lifelines.
    Higher is better; 0.5 = random, 1.0 = perfect.

    Note: log_risks are negated because lifelines expects 'predicted survival time'
          (higher = longer survival), but Cox log-risk is the opposite convention.
    """
    return concordance_index(times, -log_risks, events)


def compute_cindex_sksurv(log_risks, times, events):
    """
    C-index via scikit-survival (handles ties slightly differently).
    Returns (cindex, concordant, discordant, tied_risk, tied_time).
    """
    if not HAS_SKSURV:
        return None
    structured = np.array(
        [(bool(e), t) for e, t in zip(events, times)],
        dtype=[('event', bool), ('time', float)]
    )
    return concordance_index_censored(structured['event'], structured['time'], log_risks)


def compute_time_dependent_auc(log_risks, times, events, time_points=None, train_times=None, train_events=None):
    """
    Time-dependent AUC at specified time horizons.
    Requires a training set to fit the baseline (pass train_times / train_events).

    Returns:
        auc_values : array of AUC at each time point
        mean_auc   : integrated AUC (like AUROC but over time)
    """
    if not HAS_SKSURV:
        return None, None

    if time_points is None:
        # Default: 1, 2, 3, 5 year checkpoints (assuming time in days)
        time_points = np.array([365, 730, 1095, 1825])
        # Clip to observed range
        time_points = time_points[
            (time_points > times.min()) & (time_points < times.max())
        ]

    test_struct  = np.array([(bool(e), t) for e, t in zip(events, times)],
                            dtype=[('event', bool), ('time', float)])
    train_struct = np.array([(bool(e), t) for e, t in zip(train_events, train_times)],
                            dtype=[('event', bool), ('time', float)])

    auc_values, mean_auc = cumulative_dynamic_auc(
        train_struct, test_struct, log_risks, time_points
    )
    return auc_values, mean_auc, time_points


def compute_brier_score(
    log_risks,        # test set predictions  (n_test,)
    times,            # test set times         (n_test,)
    events,           # test set events        (n_test,)
    train_times,      # train set times        (n_train,)
    train_events,     # train set events       (n_train,)
    train_log_risks,  # train set predictions  (n_train,)  ← NEW
    time_points=None,
):
    if not HAS_SKSURV:
        return None

    if time_points is None:
        tmin = max(times.min(), 30)
        tmax = times.max() * 0.95
        time_points = np.linspace(tmin, tmax, 50)

    train_struct = np.array(
        [(bool(e), t) for e, t in zip(train_events, train_times)],
        dtype=[('event', bool), ('time', float)]
    )
    test_struct = np.array(
        [(bool(e), t) for e, t in zip(events, times)],
        dtype=[('event', bool), ('time', float)]
    )

    # Clip time_points to range valid for both train and test
    t_min_valid = max(train_times.min(), times.min(), time_points.min())
    t_max_valid = min(train_times.max(), times.max(), time_points.max())
    time_points = time_points[
        (time_points >= t_min_valid) & (time_points <= t_max_valid)
    ]
    if len(time_points) < 2:
        print("Warning: not enough valid time points for Brier score, skipping")
        return None

    from sksurv.linear_model import CoxPHSurvivalAnalysis

    # Fit on TRAIN risks + train survival structure
    cox = CoxPHSurvivalAnalysis(alpha=1e-4)
    cox.fit(train_log_risks.reshape(-1, 1), train_struct)

    # Predict survival functions for TEST samples using test risks
    surv_fns    = cox.predict_survival_function(log_risks.reshape(-1, 1))
    surv_matrix = np.row_stack([fn(time_points) for fn in surv_fns])

    return integrated_brier_score(train_struct, test_struct, surv_matrix, time_points)

# ── Kaplan-Meier stratification ───────────────────────────────────────────────
def km_stratified_plot(
    log_risks: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    endpoint: str = 'OS',
    output_path: str = None,
    n_groups: int = 2,     # 2 = median split; 3 = tertiles
):
    """
    Split patients into risk groups by predicted log-risk,
    plot KM curves and report log-rank p-value.
    """
    if n_groups == 2:
        threshold = np.median(log_risks)
        group     = (log_risks >= threshold).astype(int)
        labels    = ['Low risk', 'High risk']
        colors    = ['steelblue', 'firebrick']
    else:  # tertiles
        q33, q66  = np.percentile(log_risks, [33.3, 66.6])
        group     = np.where(log_risks < q33, 0, np.where(log_risks < q66, 1, 2))
        labels    = ['Low risk', 'Mid risk', 'High risk']
        colors    = ['steelblue', 'goldenrod', 'firebrick']

    fig, ax = plt.subplots(figsize=(8, 5))
    kmf = KaplanMeierFitter()

    for g, (label, color) in enumerate(zip(labels, colors)):
        mask = group == g
        kmf.fit(times[mask], events[mask], label=label)
        kmf.plot_survival_function(ax=ax, color=color, ci_show=True)

    # Log-rank test (pairwise for 2-group; low vs high for 3-group)
    if n_groups == 2:
        m0, m1 = group == 0, group == 1
        lr = logrank_test(times[m0], times[m1], events[m0], events[m1])
        p  = lr.p_value
    else:
        m0, m2 = group == 0, group == 2
        lr = logrank_test(times[m0], times[m2], events[m0], events[m2])
        p  = lr.p_value

    ax.set_title(f'Kaplan–Meier — {endpoint}  (log-rank p = {p:.4f})')
    ax.set_xlabel('Time (days)')
    ax.set_ylabel('Survival probability')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()

    return p


# ── Per-cancer-type C-index ───────────────────────────────────────────────────
def cindex_by_cancer_type(
    log_risks: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    cancer_types: np.ndarray,
    min_events: int = 3,        # lowered from 5 — test sets are small
) -> dict:
    results  = {}
    skipped  = {}

    for ct in np.unique(cancer_types):
        mask      = cancer_types == ct
        ev        = events[mask]
        n_samples = mask.sum()
        n_events  = int(ev.sum())

        if n_events < min_events:
            skipped[ct] = {'n_samples': int(n_samples), 'n_events': n_events}
            continue
        try:
            ci = compute_cindex(log_risks[mask], times[mask], ev)
            results[ct] = {
                'c_index'  : float(ci),
                'n_samples': int(n_samples),
                'n_events' : n_events,
            }
        except Exception as e:
            skipped[ct] = {'n_samples': int(n_samples), 'n_events': n_events, 'error': str(e)}

    print(f"\n  Cancer types evaluated : {len(results)}")
    print(f"  Cancer types skipped   : {len(skipped)} (< {min_events} events)")
    if skipped:
        skipped_str = ", ".join(
            f"{k}({v['n_events']}ev)" 
            for k, v in skipped.items()
        )
        print(f"  Skipped: {skipped_str}")

    return results   # now a dict of dicts, not dict of floats


def _plot_cindex_by_cancer_type(ct_cindex: dict, endpoint: str, output_dir: Path):
    if not ct_cindex:
        print(f"  No cancer types with enough events to plot for {endpoint}")
        return

    # ct_cindex values are now dicts with c_index, n_samples, n_events
    types  = sorted(ct_cindex, key=lambda k: ct_cindex[k]['c_index'], reverse=True)
    vals   = [ct_cindex[t]['c_index']   for t in types]
    counts = [ct_cindex[t]['n_events']  for t in types]
    ns     = [ct_cindex[t]['n_samples'] for t in types]

    fig, ax = plt.subplots(figsize=(max(8, len(types) * 0.5), 6))
    colors  = ['steelblue' if v >= 0.6 else 'salmon' for v in vals]
    bars    = ax.barh(types, vals, color=colors)

    # Annotate each bar with n_events / n_samples
    for bar, n_ev, n_s in zip(bars, counts, ns):
        ax.text(
            bar.get_width() + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f'{n_ev}ev/{n_s}',
            va='center', ha='left', fontsize=8, color='dimgray'
        )

    ax.axvline(0.5, color='black',  linestyle='--', linewidth=1, label='Random (0.5)')
    ax.axvline(np.mean(vals), color='green', linestyle='--', linewidth=1,
               label=f'Mean = {np.mean(vals):.3f}')
    ax.set_xlim(0, 1.05)
    ax.set_xlabel('C-index')
    ax.set_title(f'C-index by Cancer Type — {endpoint}')
    ax.legend(loc='lower right')
    plt.tight_layout()
    fig.savefig(output_dir / f'cindex_by_cancer_type_{endpoint}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved cancer type C-index plot → {output_dir / f'cindex_by_cancer_type_{endpoint}.png'}")

# ── Full evaluation report ────────────────────────────────────────────────────
def full_evaluation(
    log_risks: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    endpoint: str,
    output_dir: str,
    train_times: np.ndarray = None,
    train_events: np.ndarray = None,
    train_log_risks=None,
    cancer_types: np.ndarray = None,
):
    """
    Run all metrics and save plots to output_dir.
    Returns a summary dict.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {'endpoint': endpoint}

    # 1. C-index
    ci = compute_cindex(log_risks, times, events)
    summary['c_index'] = ci
    print(f"\n[{endpoint}] C-index: {ci:.4f}")

    # 2. Time-dependent AUC
    if train_times is not None and HAS_SKSURV:
        auc_vals, mean_auc, tpts = compute_time_dependent_auc(
            log_risks, times, events,
            train_times=train_times, train_events=train_events
        )
        if train_log_risks is not None:
            ibs = compute_brier_score(
                log_risks, times, events,
                train_times, train_events,
                train_log_risks,           
            )
        else:
            print("Skipping Brier score — train_log_risks not provided")
            ibs = None
        summary['time_dependent_auc'] = {
            int(t): float(a) for t, a in zip(tpts, auc_vals)
        }
        summary['mean_auc'] = float(mean_auc)
        print(f"[{endpoint}] Mean time-dependent AUC: {mean_auc:.4f}")
        for t, a in zip(tpts, auc_vals):
            print(f"  AUC at {int(t)} days: {a:.4f}")

        # 3. Brier score
        #ibs = compute_brier_score(
        #    log_risks, times, events,
        #    train_times=train_times, train_events=train_events
        #)
        if ibs is not None:
            summary['integrated_brier_score'] = float(ibs)
            print(f"[{endpoint}] Integrated Brier Score: {ibs:.4f}")

    # 4. KM plot
    p = km_stratified_plot(
        log_risks, times, events,
        endpoint=endpoint,
        output_path=str(output_dir / f'km_{endpoint}.png')
    )
    summary['logrank_p'] = float(p)
    print(f"[{endpoint}] Log-rank p-value: {p:.6f}")

    # 5. Per-cancer-type C-index
    if cancer_types is not None:
        print(f"\n[{endpoint}] Computing per-cancer-type C-index...")
        print(f"  Unique cancer types in test set : {len(np.unique(cancer_types))}")
        print(f"  Samples with cancer_type=None   : {sum(ct == 'None' or ct is None for ct in cancer_types)}")

        ct_cindex = cindex_by_cancer_type(log_risks, times, events, cancer_types)

        # Flatten for JSON — store full info
        summary['cindex_by_cancer_type'] = ct_cindex

        # Also store a flat version for easy reading
        summary['cindex_by_cancer_type_flat'] = {
            ct: v['c_index'] for ct, v in ct_cindex.items()
        }

        _plot_cindex_by_cancer_type(ct_cindex, endpoint, output_dir)
    else:
        print(f"\n[{endpoint}] Skipping per-cancer-type C-index — cancer_types is None")
        print("  To enable: ensure 'primary_disease' is stored in your .pt files")
        print("  and that survival_collate_fn passes 'cancer_type' through batches")

    return summary


