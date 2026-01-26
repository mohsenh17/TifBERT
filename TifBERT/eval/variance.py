import pandas as pd

# Load the files
actual = pd.read_csv("outputs/actual.tsv", sep="\t", index_col=0)
pred   = pd.read_csv("outputs/predicted.tsv", sep="\t", index_col=0)

# --- 1. Variance for each gene ---
actual_var = actual.var(axis=1)
pred_var   = pred.var(axis=1)

# --- 2. Top 20 highest-variance genes in each ---
top20_actual_genes = actual_var.sort_values(ascending=False).head(20)
top20_pred_genes   = pred_var.sort_values(ascending=False).head(20)

# --- 3. Create reports ---
report_actual = pd.DataFrame({
    "actual_variance": top20_actual_genes,
    "predicted_variance": pred_var.loc[top20_actual_genes.index]
})

report_pred = pd.DataFrame({
    "predicted_variance": top20_pred_genes,
    "actual_variance": actual_var.loc[top20_pred_genes.index]
})

# --- 4. Save both reports ---
report_actual.to_csv("outputs/top20_by_actual_variance.tsv", sep="\t")
report_pred.to_csv("outputs/top20_by_predicted_variance.tsv", sep="\t")

print("Top 20 by actual variance:")
print(report_actual)

print("\nTop 20 by predicted variance:")
print(report_pred)
