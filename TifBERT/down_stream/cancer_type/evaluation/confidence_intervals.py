from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    top_k_accuracy_score,
)


def bootstrap_metrics_ci(
    prediction_csv: Path,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    random_state: int = 42,
) -> Dict[str, Tuple[float, float, float]]:
    """
    Compute bootstrap confidence intervals for classification metrics.

    Parameters
    ----------
    prediction_csv : Path
        CSV file containing predictions.
    n_bootstrap : int
        Number of bootstrap resamples.
    ci : float
        Confidence level (default 0.95).
    random_state : int
        Random seed.

    Returns
    -------
    dict
        metric -> (mean, lower_CI, upper_CI)
    """

    rng = np.random.default_rng(random_state)

    df = pd.read_csv(prediction_csv)

    y_true = df["true_label"].values
    y_pred = df["predicted_label"].values

    prob_cols = [c for c in df.columns if c.startswith("prob_class_")]
    y_prob = df[prob_cols].values

    n_samples = len(df)

    results = {
        "accuracy": [],
        "f1_macro": [],
        "f1_weighted": [],
        "mcc": [],
        "top3_accuracy": [],
        "auc_macro": [],
    }

    for _ in range(n_bootstrap):

        # sample indices with replacement
        idx = rng.integers(0, n_samples, n_samples)

        yt = y_true[idx]
        yp = y_pred[idx]
        yp_prob = y_prob[idx]

        try:
            results["accuracy"].append(
                accuracy_score(yt, yp)
            )

            results["f1_macro"].append(
                f1_score(yt, yp, average="macro")
            )

            results["f1_weighted"].append(
                f1_score(yt, yp, average="weighted")
            )

            results["mcc"].append(
                matthews_corrcoef(yt, yp)
            )

            results["top3_accuracy"].append(
                top_k_accuracy_score(
                    yt, yp_prob, k=3
                )
            )

            results["auc_macro"].append(
                roc_auc_score(
                    yt,
                    yp_prob,
                    multi_class="ovr",
                    average="macro",
                )
            )

        except ValueError:
            # happens if a bootstrap sample misses a class
            continue

    alpha = (1 - ci) / 2

    summary = {}

    for metric, values in results.items():
        values = np.array(values)

        lower = np.quantile(values, alpha)
        upper = np.quantile(values, 1 - alpha)

        summary[metric] = (
            float(values.mean()),
            float(lower),
            float(upper),
        )

    return summary

if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    ci_results = bootstrap_metrics_ci(
        args[0],
        n_bootstrap=2000,
    )
    print(args[0].split('/')[1])
    for k, v in ci_results.items():
        print(f"{k}: mean={v[0]:.4f}  CI=[{v[1]:.4f}, {v[2]:.4f}]")