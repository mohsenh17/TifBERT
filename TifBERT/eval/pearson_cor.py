import pandas as pd
import numpy as np

# Load TSVs
actual_df = pd.read_csv("outputs/actual.tsv", sep="\t", index_col=0)
pred_df   = pd.read_csv("outputs/predicted.tsv", sep="\t", index_col=0)

# Ensure same genes and same sample order
common_genes = actual_df.index.intersection(pred_df.index)
common_samples = actual_df.columns.intersection(pred_df.columns)

actual_df = actual_df.loc[common_genes, common_samples]
pred_df = pred_df.loc[common_genes, common_samples]

def per_gene_pearson(actual, predicted):
    actual = actual.values
    predicted = predicted.values

    # Center
    actual_c = actual - actual.mean(axis=1, keepdims=True)
    pred_c   = predicted - predicted.mean(axis=1, keepdims=True)

    # Numerator
    num = np.sum(actual_c * pred_c, axis=1)

    # Denominator
    denom = np.sqrt(
        np.sum(actual_c ** 2, axis=1) *
        np.sum(pred_c ** 2, axis=1)
    )

    # Safe division
    r = np.divide(num, denom, out=np.zeros_like(num), where=denom != 0)
    return r

per_gene_r = per_gene_pearson(actual_df, pred_df)

corr_df = pd.DataFrame({
    "gene": actual_df.index,
    "pearson_r": per_gene_r
}).set_index("gene")

corr_df.to_csv("outputs/per_gene_pearson.tsv", sep="\t")

print(corr_df["pearson_r"].mean())
print(corr_df["pearson_r"].median())

print(corr_df.sort_values("pearson_r", ascending=False).head(20))
print(corr_df.sort_values("pearson_r").head(20))

# 1. Distribution of correlations
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 5))
plt.hist(corr_df["pearson_r"], bins=100, edgecolor='black')
plt.axvline(0, color='red', linestyle='--', label='No correlation')
plt.axvline(corr_df["pearson_r"].mean(), color='green', linestyle='--', label='Mean')
plt.axvline(corr_df["pearson_r"].median(), color='blue', linestyle='--', label='Median')
plt.xlabel("Pearson r")
plt.ylabel("Number of genes")
plt.legend()
plt.title("Distribution of Per-Gene Correlations")
plt.savefig("outputs/per_gene_pearson_distribution.pdf")

# 2. Performance breakdown
print(f"Excellent (r > 0.7): {(corr_df['pearson_r'] > 0.7).sum()} genes")
print(f"Good (0.5 < r ≤ 0.7): {((corr_df['pearson_r'] > 0.5) & (corr_df['pearson_r'] <= 0.7)).sum()} genes")
print(f"Moderate (0.3 < r ≤ 0.5): {((corr_df['pearson_r'] > 0.3) & (corr_df['pearson_r'] <= 0.5)).sum()} genes")
print(f"Weak (0 < r ≤ 0.3): {((corr_df['pearson_r'] > 0) & (corr_df['pearson_r'] <= 0.3)).sum()} genes")
print(f"Anti-correlated (r < 0): {(corr_df['pearson_r'] < 0).sum()} genes")

# 3. Check if well-predicted genes have specific properties
# (e.g., higher expression, lower variance)

# Add mean expression and variance to corr_df
corr_df['mean_expr'] = actual_df.mean(axis=1)
corr_df['variance'] = actual_df.var(axis=1)
corr_df['cv'] = actual_df.std(axis=1) / (actual_df.mean(axis=1) + 1e-10)  # coefficient of variation

# Categorize
corr_df['category'] = pd.cut(
    corr_df['pearson_r'], 
    bins=[-1, 0, 0.3, 0.5, 0.7, 1],
    labels=['Anti-correlated', 'Weak', 'Moderate', 'Good', 'Excellent']
)

# Compare characteristics
print(corr_df.groupby('category')[['mean_expr', 'variance', 'cv']].median())

# Are anti-correlated genes low expression?
print("\nAnti-correlated genes stats:")
print(corr_df[corr_df['pearson_r'] < 0][['mean_expr', 'variance']].describe())

print("\nExcellent genes stats:")
print(corr_df[corr_df['pearson_r'] > 0.7][['mean_expr', 'variance']].describe())

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Plot 1: Pearson r vs mean expression
axes[0].scatter(corr_df['mean_expr'], corr_df['pearson_r'], alpha=0.3, s=1)
axes[0].axhline(0, color='red', linestyle='--')
axes[0].set_xlabel('Mean Expression')
axes[0].set_ylabel('Pearson r')
axes[0].set_title('Correlation vs Mean Expression')

# Plot 2: Pearson r vs variance
axes[1].scatter(corr_df['variance'], corr_df['pearson_r'], alpha=0.3, s=1)
axes[1].axhline(0, color='red', linestyle='--')
axes[1].set_xlabel('Variance')
axes[1].set_ylabel('Pearson r')
axes[1].set_title('Correlation vs Variance')

# Plot 3: Pearson r vs CV
axes[2].scatter(corr_df['cv'], corr_df['pearson_r'], alpha=0.3, s=1)
axes[2].axhline(0, color='red', linestyle='--')
axes[2].set_xlabel('Coefficient of Variation')
axes[2].set_ylabel('Pearson r')
axes[2].set_title('Correlation vs CV')

plt.tight_layout()
plt.savefig("outputs/gene_property_correlation.pdf")

# Correlation metrics
print("\nCorrelation between gene properties and prediction quality:")
print(f"r(mean_expr, pearson_r) = {corr_df[['mean_expr', 'pearson_r']].corr().iloc[0,1]:.3f}")
print(f"r(variance, pearson_r) = {corr_df[['variance', 'pearson_r']].corr().iloc[0,1]:.3f}")
print(f"r(cv, pearson_r) = {corr_df[['cv', 'pearson_r']].corr().iloc[0,1]:.3f}")