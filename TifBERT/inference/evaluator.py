import json
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from collections import defaultdict
import pandas as pd
import seaborn as sns

class FeaturePredictionEvaluator:
    def __init__(self, jsonl_path):
        self.records = []
        with open(jsonl_path, "r") as f:
            for line in f:
                self.records.append(json.loads(line))

    def evaluate(self):
        mae_list = []
        rmse_list = []

        for rec in tqdm(self.records, desc="Evaluating"):
            pred = np.array(rec["predicted_features"])
            true = np.array(rec["true_features"])
            true = true[: pred.shape[0]]

            is_pad = (true == -3.0).all(axis=1)
            is_cls = (true == -1.0).all(axis=1)
            is_sep = (true == -2.0).all(axis=1)

            # Keep only rows that are NOT any of the above
            mask = ~(is_pad | is_cls | is_sep)   
            mask = mask[: pred.shape[0]]


            pred = pred[mask]
            true = true[mask]
            
            mae = np.mean(np.abs(pred - true))
            rmse = np.sqrt(np.mean((pred - true)**2))

            mae_list.append(mae)
            rmse_list.append(rmse)

        results = {
            "global_mae": float(np.mean(mae_list)),
            "global_rmse": float(np.mean(rmse_list)),
            "n_samples": len(self.records)
        }
        return results

    def per_sample_errors(self):
        sample_errors = {}

        for rec in self.records:
            pred = np.array(rec["predicted_features"])
            true = np.array(rec["true_features"])
            true = true[: pred.shape[0]]
            
            is_pad = (true == -3.0).all(axis=1)
            is_cls = (true == -1.0).all(axis=1)
            is_sep = (true == -2.0).all(axis=1)

            # Keep only rows that are NOT any of the above
            mask = ~(is_pad | is_cls | is_sep)   
            mask = mask[: pred.shape[0]]


            pred = pred[mask]
            true = true[mask]

            mae = np.mean(np.abs(pred - true))
            rmse = np.sqrt(np.mean((pred - true)**2))

            if rec["sample_id"] not in sample_errors:
                sample_errors[rec["sample_id"]] = {'mae':[], 'rmse':[]}
            
            sample_errors[rec["sample_id"]]['mae'].append(float(mae))
            sample_errors[rec["sample_id"]]['rmse'].append(float(rmse))
        print("shape of sample_errors:", len(sample_errors) )

        return sample_errors
    
    def _mask_valid(self, true):
        is_pad = (true == -3.0).all(axis=1)
        is_cls = (true == -1.0).all(axis=1)
        is_sep = (true == -2.0).all(axis=1)
        return ~(is_pad | is_cls | is_sep)

    def evaluate_by_position_with_percentiles(self, max_positions=40, percentiles=(10, 50, 90)):
        """
        Infer positions from order of appearance of each sample_id.
        Works even if different samples have 28, 29, 30, ... windows.
        Also computes percentiles per position.
        """

        sample_window_counter = defaultdict(int)

        pos_mae = [[] for _ in range(max_positions)]
        pos_rmse = [[] for _ in range(max_positions)]

        for rec in tqdm(self.records, desc="Evaluating Positions"):
            sample_id = rec["sample_id"]

            pos = sample_window_counter[sample_id]
            sample_window_counter[sample_id] += 1

            if pos >= max_positions:
                continue

            pred = np.array(rec["predicted_features"])
            true = np.array(rec["true_features"])
            true = true[: pred.shape[0]]

            mask = self._mask_valid(true)
            pred = pred[mask]
            true = true[mask]

            mae = np.mean(np.abs(pred - true))
            rmse = np.sqrt(np.mean((pred - true) ** 2))

            pos_mae[pos].append(mae)
            pos_rmse[pos].append(rmse)

        # Trim empty tail positions
        last_valid_pos = max(i for i, v in enumerate(pos_mae) if len(v) > 0)

        pos_mae = pos_mae[: last_valid_pos + 1]
        pos_rmse = pos_rmse[: last_valid_pos + 1]

        # Means
        pos_mae_avg = [float(np.mean(v)) for v in pos_mae]
        pos_rmse_avg = [float(np.mean(v)) for v in pos_rmse]

        # Percentiles
        pos_mae_pct = {
            p: [float(np.percentile(v, p)) for v in pos_mae] for p in percentiles
        }
        pos_rmse_pct = {
            p: [float(np.percentile(v, p)) for v in pos_rmse] for p in percentiles
        }

        return {
            "mae_mean": pos_mae_avg,
            "rmse_mean": pos_rmse_avg,
            "mae_percentiles": pos_mae_pct,
            "rmse_percentiles": pos_rmse_pct,
        }

    def plot_position_errors(self, max_positions=40, save_path="figures/position_errors.pdf", percentiles=(10, 90)):
        stats = self.evaluate_by_position_with_percentiles(
            max_positions=max_positions,
            percentiles=percentiles,
        )

        mae_mean = stats["mae_mean"]
        rmse_mean = stats["rmse_mean"]

        mae_lo = stats["mae_percentiles"][percentiles[0]]
        mae_hi = stats["mae_percentiles"][percentiles[1]]

        rmse_lo = stats["rmse_percentiles"][percentiles[0]]
        rmse_hi = stats["rmse_percentiles"][percentiles[1]]

        x = np.arange(len(mae_mean))

        plt.figure(figsize=(10, 5))

        # MAE mean + band
        plt.plot(x, mae_mean, marker="o", label="MAE (mean)")
        plt.fill_between(x, mae_lo, mae_hi, alpha=0.2, label=f"MAE {percentiles[0]}–{percentiles[1]} pct")

        # RMSE mean + band
        #plt.plot(x, rmse_mean, marker="o", label="RMSE (mean)")
        #plt.fill_between(x, rmse_lo, rmse_hi, alpha=0.2, label=f"RMSE {percentiles[0]}–{percentiles[1]} pct")

        plt.xlabel("Position index")
        plt.ylabel("Error")
        plt.title("MAE per inferred position (with percentiles)")
        plt.grid(True)
        plt.legend()

        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()

    
    def compute_per_gene_errors(self, save_path="outputs/per_gene_errors.json"):
        """
        Computes MAE and RMSE for each gene across all samples.
        If a gene appears multiple times (due to overlap), averages them.
        Requires that each record includes: "tokens": [list-of-names]
        """

        gene_mae_values = defaultdict(list)
        gene_rmse_values = defaultdict(list)

        for rec in tqdm(self.records, desc="Computing per-gene errors"):

            pred = np.array(rec["predicted_features"])
            true = np.array(rec["true_features"])
            gene_ids = rec["tokens"]  # must exist

            true = true[: pred.shape[0]]
            gene_ids = gene_ids[: pred.shape[0]]

            mask = self._mask_valid(true)
            pred = pred[mask]
            true = true[mask]
            gene_ids = np.array(gene_ids)[mask]

            # Per-gene per-token error
            abs_err = np.abs(pred - true).mean(axis=1)      # per-token MAE
            sq_err = ((pred - true) ** 2).mean(axis=1)      # per-token MSE

            for gid, mae_tok, mse_tok in zip(gene_ids, abs_err, sq_err):
                gene_mae_values[gid].append(float(mae_tok))
                gene_rmse_values[gid].append(float(mse_tok))

        # Average over occurrences of each gene
        gene_errors = {
            gid: {
                "mae": float(np.mean(gene_mae_values[gid])),
                "rmse": float(np.sqrt(np.mean(gene_rmse_values[gid]))),
                "count": len(gene_mae_values[gid])
            }
            for gid in gene_mae_values
        }

        # Save to disk
        with open(save_path, "w") as f:
            json.dump(gene_errors, f, indent=2)

        return gene_errors

    def plot_gene_errors(self, gene_errors, save_path="figures/per_gene_per_count.png", top_n=None):
        """
        Plot MAE and RMSE in one line plot, sorted by count (high → low).
        """

        # Convert dict → list [(gid, mae, rmse, count)]
        data = [
            (gid, vals["mae"], vals["rmse"], vals["count"])
            for gid, vals in gene_errors.items()
        ]
        # Sort by count (desc)
        data.sort(key=lambda x: x[3], reverse=True)
        print(data[-5:])

        if top_n:
            data = data[:top_n]

        gene_ids = [x[0] for x in data]
        mae_vals = [x[1] for x in data]
        rmse_vals = [x[2] for x in data]

        plt.figure(figsize=(14, 6))

        plt.plot(mae_vals, label="MAE", linewidth=2)
        #plt.plot(rmse_vals, label="RMSE", linewidth=2)

        plt.title("MAE per Gene (sorted by count)")
        plt.xlabel("Genes (sorted by count high→low)")
        plt.ylabel("Error")
        plt.legend()
        plt.tight_layout()


        # X-ticks optional (only visible if top_n small)
        if top_n and top_n <= 50:
            plt.xticks(range(len(gene_ids)), gene_ids, rotation=90)
        else:
            plt.xticks([])  # avoid clutter
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()
    
    def plot_error_vs_true_expression(self, n_bins=40, save_path="figures/error_vs_expression.png"):
        """
        Plots how prediction error changes as a function of true expression magnitude.
        Shows:
        - scatter plot of true magnitude vs abs error
        - binned mean trend line
        """

        true_vals_all = []
        abs_err_all = []

        for rec in tqdm(self.records, desc="Collecting errors for expression vs error plot"):
            pred = np.array(rec["predicted_features"])
            true = np.array(rec["true_features"])
            true = true[: pred.shape[0]]

            mask = self._mask_valid(true)

            pred = pred[mask]
            true = true[mask]

            # Compute per-token absolute error (mean across feature dims)
            abs_err = np.abs(pred - true).mean(axis=1)

            # Compute true magnitude per token
            # If true is 1D, this is just abs(true), so this generalizes both cases.
            true_mag = np.abs(true).mean(axis=1)

            true_vals_all.append(true_mag)
            abs_err_all.append(abs_err)

        # Flatten lists
        true_vals_all = np.concatenate(true_vals_all)
        abs_err_all = np.concatenate(abs_err_all)

        # -----------------------------
        # Compute binned averages
        # -----------------------------
        bins = np.linspace(true_vals_all.min(), true_vals_all.max(), n_bins + 1)
        bin_indices = np.digitize(true_vals_all, bins) - 1  # 0-indexed

        binned_means = []
        bin_centers = []

        for i in range(n_bins):
            mask_bin = bin_indices == i
            if np.sum(mask_bin) > 0:
                binned_means.append(abs_err_all[mask_bin].mean())
                bin_centers.append((bins[i] + bins[i+1]) / 2)

        # -----------------------------
        # Plot
        # -----------------------------
        plt.figure(figsize=(10, 6))

        # Scatter plot (subsample if too large)
        if len(true_vals_all) > 50000:
            idx = np.random.choice(len(true_vals_all), 50000, replace=False)
            plt.scatter(true_vals_all[idx], abs_err_all[idx], alpha=0.15, s=8, label="Samples")
        else:
            plt.scatter(true_vals_all, abs_err_all, alpha=0.15, s=8, label="Samples")

        # Trend line
        plt.plot(bin_centers, binned_means, color="black", linewidth=2, label="Binned Mean Error")

        plt.xlabel("True Expression Magnitude (mean abs value)")
        plt.ylabel("Absolute Error")
        plt.title("Error vs True Expression Magnitude")
        plt.grid(True)
        plt.legend()

        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()
    
    def plot_error_vs_gene_variability(self, gene_errors, save_path="figures/error_vs_variability.png", n_bins=40):
        """
        Computes per-gene variability (std of true expression across all samples)
        and compares it against prediction error (MAE).
        Requires that self.records include 'true_features' and 'tokens'.
        Uses the same masking logic as other methods.
        """

        # 1. Collect all true values per gene across dataset
        gene_true_values = defaultdict(list)

        for rec in tqdm(self.records, desc="Collecting true expression per gene"):
            true = np.array(rec["true_features"])
            gene_ids = rec["tokens"]

            true = true[: len(gene_ids)]
            mask = self._mask_valid(true)

            true = true[mask]
            gene_ids = np.array(gene_ids)[mask]

            # Collapse per-dimension if multi-dimensional
            true_mag = true.mean(axis=1)

            for gid, val in zip(gene_ids, true_mag):
                gene_true_values[gid].append(float(val))

        # 2. Compute variability (std) per gene
        gene_variability = {
            gid: np.std(vals) 
            for gid, vals in gene_true_values.items() 
            if len(vals) > 1     # need >1 value to compute std
        }

        # 3. Align with your existing per-gene MAE
        var_list = []
        err_list = []

        for gid, var in gene_variability.items():
            if gid in gene_errors:
                var_list.append(var)
                err_list.append(gene_errors[gid]["mae"])

        var_list = np.array(var_list)
        err_list = np.array(err_list)

        # -------------------------
        # Plot
        # -------------------------
        plt.figure(figsize=(10, 6))

        # scatter
        plt.scatter(var_list, err_list, alpha=0.3, s=12, label="Genes")

        # binned trend line
        bins = np.linspace(var_list.min(), var_list.max(), n_bins + 1)
        bin_centers = []
        bin_means = []

        idx = np.digitize(var_list, bins) - 1

        for i in range(n_bins):
            mask_bin = idx == i
            if np.sum(mask_bin) > 0:
                bin_centers.append((bins[i] + bins[i+1]) / 2)
                bin_means.append(err_list[mask_bin].mean())

        plt.plot(bin_centers, bin_means, color="black", linewidth=2, label="Binned Mean Error")

        plt.xlabel("Per-Gene Variability (Std of True Expression Across Samples)")
        plt.ylabel("Mean Absolute Error (MAE)")
        plt.title("Error vs Gene Expression Variability")
        plt.grid(True)
        plt.legend()

        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()

        return gene_variability

    def plot_calibration_curve(self, n_bins=40, save_path="figures/calibration_plot.png"):
        """
        Plots a calibration curve for continuous expression prediction.
        Bins tokens by predicted expression value and compares bin-mean predicted vs true.
        """

        all_pred = []
        all_true = []

        for rec in tqdm(self.records, desc="Collecting data for calibration"):
            pred = np.array(rec["predicted_features"])
            true = np.array(rec["true_features"])

            true = true[: pred.shape[0]]
            mask = self._mask_valid(true)

            pred = pred[mask]
            true = true[mask]

            # Collapse multi-dimensional predictions
            pred_mag = pred.mean(axis=1)
            true_mag = true.mean(axis=1)
 
            all_pred.append(pred_mag)
            all_true.append(true_mag)

        all_pred = np.concatenate(all_pred)
        all_true = np.concatenate(all_true)

        # -----------------------
        # Create bins on predicted values
        # -----------------------
        bins = np.linspace(all_pred.min(), all_pred.max(), n_bins + 1)
        bin_indices = np.digitize(all_pred, bins) - 1  # convert to 0-indexed

        pred_means = []
        true_means = []
        bin_centers = []

        for i in range(n_bins):
            mask_bin = bin_indices == i
            if mask_bin.sum() == 0:
                continue

            pred_means.append(all_pred[mask_bin].mean())
            true_means.append(all_true[mask_bin].mean())
            bin_centers.append((bins[i] + bins[i+1]) / 2)

        pred_means = np.array(pred_means)
        true_means = np.array(true_means)
        bin_centers = np.array(bin_centers)

        # -----------------------
        # Plot calibration
        # -----------------------
        plt.figure(figsize=(7, 7))

        # Predicted vs true curve
        plt.plot(pred_means, true_means, marker="o", label="Calibration Curve")

        # Perfect calibration (y = x)
        min_val = min(pred_means.min(), true_means.min())
        max_val = max(pred_means.max(), true_means.max())
        plt.plot([min_val, max_val], [min_val, max_val], "k--", label="Perfect Calibration")

        plt.xlabel("Average Predicted Expression (per bin)")
        plt.ylabel("Average True Expression (per bin)")
        plt.title("Calibration Plot for Continuous Gene Expression")
        plt.grid(True)
        plt.legend()

        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()
    

    def plot_error_vs_sample_phenotype(self, tsv_path="cancer_type_common_samples_numeric.tsv",
                                    error_metric="mae",
                                    save_path="figures/error_vs_phenotype.png"):
        """
        Plots per-sample prediction error (MAE or RMSE) grouped by sample phenotype (tumor type).
        
        Parameters:
            tsv_path: path to the TSV containing sample -> tumor type mapping
            error_metric: "mae" or "rmse"
        """

        # 1. Load phenotype table
        phenotype_df = pd.read_csv(tsv_path, sep="\t")
        # Columns: sample, sample_type_id, sample_type, _primary_disease, _primary_disease_numeric

        # 2. Get per-sample errors
        sample_errors = self.per_sample_errors()  # returns dict: sample_id -> {'mae':[], 'rmse':[]}

        # Compute average per sample
        data_rows = []
        for sample_id, errs in sample_errors.items():
            if sample_id in phenotype_df['sample'].values:
                avg_err = np.mean(errs[error_metric])
                # Get phenotype info
                pheno_row = phenotype_df[phenotype_df['sample'] == sample_id].iloc[0]
                data_rows.append({
                    "sample": sample_id,
                    "error": avg_err,
                    "sample_type": pheno_row["_primary_disease"]
                })
            else:
                print(f"Warning: sample_id {sample_id} not found in phenotype table.")
                exit()

        error_df = pd.DataFrame(data_rows)
        print("shape of error_df:", error_df.shape)

        # 3. Plot
        plt.figure(figsize=(14, 6))
        sns.boxplot(x="sample_type", y="error", data=error_df)
        sns.stripplot(x="sample_type", y="error", data=error_df, color="black", alpha=0.3, jitter=True)

        plt.xticks(rotation=45, ha="right")
        plt.ylabel(f"Per-Sample {error_metric.upper()}")
        plt.xlabel("Tumor Type")
        plt.title(f"{error_metric.upper()} by Tumor Type")
        plt.grid(axis="y")
        plt.tight_layout()

        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()
    
        
    def plot_avg_expression_per_sample_by_cancer(self, expression_tsv='batch_norm.tsv', phenotype_tsv='cancer_type_common_samples_numeric.tsv'
                                                 , save_path="figures/avg_expression_per_sample_by_cancer.png"):
        # 1. Load expression and phenotype
        exp_df = pd.read_csv(expression_tsv, sep="\t", index_col=0).transpose()  # samples x genes
        pheno_df = pd.read_csv(phenotype_tsv, sep="\t")  # sample -> tumor type

        # 2. Compute per-sample MAE
        sample_ids = []
        for rec in self.records:
            sample_ids.append(rec["sample_id"])

        # 3. Merge expression with phenotype
        exp_df = exp_df.loc[sample_ids]  # only samples we have predictions for
        exp_df['avg_expression'] = exp_df.mean(axis=1)
        exp_df = exp_df.merge(pheno_df, left_index=True, right_on='sample')

        # 4. Boxplot of gene expression per cancer type
        plt.figure(figsize=(14, 6))
        sns.boxplot(x="_primary_disease", y="avg_expression", data=exp_df)
        sns.stripplot(x="_primary_disease", y="avg_expression", data=exp_df, color="black", alpha=0.3, jitter=True)
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("Average Gene Expression per Sample")
        plt.xlabel("Tumor Type")
        plt.title("Average Gene Expression per Sample by Cancer Type")
        plt.grid(axis="y")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()


    def plot_expression_vs_accuracy_by_cancer(
        self,
        expression_tsv="batch_norm.tsv",
        phenotype_tsv="cancer_type_common_samples_numeric.tsv",
        save_path="figures/expression_vs_accuracy_by_cancer.pdf",
        top_n_labels=5,
        min_size=50,      # min marker size
        max_size=300      # max marker size
    ):
        import pandas as pd
        import numpy as np
        import seaborn as sns
        import matplotlib.pyplot as plt

        # 1. Load expression and phenotype
        exp_df = pd.read_csv(expression_tsv, sep="\t", index_col=0).transpose()  # samples x genes
        pheno_df = pd.read_csv(phenotype_tsv, sep="\t")  # must contain: sample, _primary_disease

        # 2. Compute per-sample MAE
        sample_mae = {}

        for rec in self.records:
            sid = rec["sample_id"]
            pred = np.array(rec["predicted_features"])
            true = np.array(rec["true_features"])
            true = true[: pred.shape[0]]

            mask = self._mask_valid(true)
            pred = pred[mask]
            true = true[mask]

            mae = np.mean(np.abs(pred - true))
            sample_mae[sid] = mae

        mae_df = pd.DataFrame.from_dict(sample_mae, orient="index", columns=["mae"])
        mae_df.index.name = "sample"

        # 3. Compute per-sample average expression
        exp_df = exp_df.loc[exp_df.index.intersection(mae_df.index)]
        exp_df["avg_expression"] = exp_df.mean(axis=1)

        # 4. Merge everything
        df = (
            exp_df[["avg_expression"]]
            .merge(mae_df, left_index=True, right_index=True)
            .merge(pheno_df, left_index=True, right_on="sample")
        )

        # 5. Aggregate per cancer type
        cancer_stats = (
            df.groupby("_primary_disease")
            .agg(
                mean_expression=("avg_expression", "mean"),
                mean_mae=("mae", "mean"),
                n=("mae", "size"),
            )
            .reset_index()
        )
        # 6. Fit regression and compute residuals
        fit = np.poly1d(np.polyfit(cancer_stats["mean_expression"], cancer_stats["mean_mae"], 1))
        cancer_stats["residual"] = cancer_stats["mean_mae"] - fit(cancer_stats["mean_expression"])

        # 7. Assign a color to each cancer type
        unique_cancers = cancer_stats["_primary_disease"].unique()
        palette = sns.color_palette("husl", len(unique_cancers))

        color_map = dict(zip(unique_cancers, palette))

        # 8. Scale marker size by number of samples
        n_min, n_max = cancer_stats["n"].min(), cancer_stats["n"].max()
        # Linear interpolation to marker size
        cancer_stats["size"] = min_size + (cancer_stats["n"] - n_min) / (n_max - n_min) * (max_size - min_size)

        # 9. Plot scatter with color per cancer type and size proportional to n
        plt.figure(figsize=(10, 6))
        for _, row in cancer_stats.iterrows():
            plt.scatter(
                row["mean_expression"],
                row["mean_mae"],
                color=color_map[row["_primary_disease"]],
                s=row["size"],
                edgecolor="k",
            )

        # Regression line
        x_vals = np.linspace(cancer_stats["mean_expression"].min(), cancer_stats["mean_expression"].max(), 100)
        plt.plot(x_vals, fit(x_vals), color="black", linestyle="--", label="Trend line")

        # Label only top outliers
        top_outliers = cancer_stats.nlargest(top_n_labels, "residual")
        for _, row in top_outliers.iterrows():
            plt.text(
                row["mean_expression"],
                row["mean_mae"],
                row["_primary_disease"],
                fontsize=9,
                ha="left",
                va="bottom",
            )

        plt.xlabel("Mean Gene Expression per Cancer Type")
        plt.ylabel("Mean MAE per Cancer Type")
        plt.title("Expression vs Prediction Error Across Cancer Types")
        plt.grid(True)
        plt.tight_layout()

        # Create legend for cancer types
        handles = [
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color_map[c], markersize=8, label=c)
            for c in unique_cancers
        ]
        plt.legend(handles=handles, title="Cancer Type", bbox_to_anchor=(1.05, 1), loc='upper left')

        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()
        # Optional: print correlation
        corr = cancer_stats["mean_expression"].corr(cancer_stats["mean_mae"])
        print(f"Pearson correlation between expression and MAE: {corr:.3f}")


eval = FeaturePredictionEvaluator("GTEx_outputs/gene_feature_predictions.jsonl")
#sample_var = eval.compute_sample_variance()
#sample_err = eval.compute_sample_error_df()
#df = merge_with_cancer_type(sample_var, sample_err, tsv_path="/home/mohsen/work/yorku/datasets/PANCAN/classification/cancer_type_common_samples_numeric_subsamples.tsv")

#plot_error_vs_variance(df)
#plot_variance_by_cancer_type(df)
#print_correlations(df)
#eval.plot_avg_expression_per_sample_by_cancer(phenotype_tsv="/home/mohsen/work/yorku/datasets/PANCAN/classification/cancer_type_common_samples_numeric.tsv", expression_tsv='/home/mohsen/work/yorku/datasets/PANCAN/gene_expression_RNAseq/batch_norm.tsv')
#eval.plot_error_vs_sample_phenotype(tsv_path="/home/mohsen/work/yorku/datasets/PANCAN/classification/cancer_type_common_samples_numeric.tsv", error_metric="mae")
#eval.plot_calibration_curve()
#eval.plot_error_vs_true_expression()
#eval.plot_position_errors(max_positions=35)
#eval.plot_expression_vs_accuracy_by_cancer(phenotype_tsv="/home/mohsen/work/yorku/datasets/PANCAN/classification/cancer_type_common_samples_numeric.tsv", expression_tsv='/home/mohsen/work/yorku/datasets/PANCAN/gene_expression_RNAseq/batch_norm.tsv')
#per_gene = eval.compute_per_gene_errors("outputs/per_gene_errors.json")
#eval.plot_error_vs_gene_variability(per_gene)
#plot_gene_errors = eval.plot_gene_errors(per_gene)
summary = eval.evaluate()
#sample_errors = eval.per_sample_errors()

print(summary)
#
# 
#print(sample_errors)


