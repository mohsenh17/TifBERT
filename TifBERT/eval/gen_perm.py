import pandas as pd
import random
from tqdm import tqdm

# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------
N_PER_TYPE = 10
OUTPUT = "p_test_with_original_and_permuted.txt"
random.seed(42)

# ---------------------------------------------------------
# LOAD p_test.txt
# ---------------------------------------------------------

seq_data = []
with open("/home/mohsen/work/yorku/datasets/PANCAN/gene_expression_RNAseq/passages/gene_passage_test.txt") as f:
    for line in f:
        line = line.strip()
        if not line: continue
        sample, genes = line.split(":")
        seq_data.append((sample.strip(), genes.strip().split()))

df_seq = pd.DataFrame(seq_data, columns=["sample", "genes"])

# ---------------------------------------------------------
# LOAD metadata
# ---------------------------------------------------------

df_meta = pd.read_csv("/home/mohsen/work/yorku/datasets/PANCAN/classification/cancer_type_common_samples_numeric_filtered.tsv", sep="\t")
df = df_meta.merge(df_seq, on="sample", how="inner")

print("Merged dataset size:", len(df))

# ---------------------------------------------------------
# PERMUTATION FUNCTIONS
# ---------------------------------------------------------

def small_permutation(genes):
    g = genes.copy()
    n = len(g)
    num_swaps = max(1, n // 50)
    for _ in range(num_swaps):
        i = random.randint(0, n-2)
        g[i], g[i+1] = g[i+1], g[i]
    return g

def block_rotation(genes):
    g = genes.copy()
    n = len(g)
    if n < 3: return g
    b1 = g[: n//3]
    b2 = g[n//3 : 2*n//3]
    b3 = g[2*n//3 :]
    return b2 + b3 + b1

def inner_block_shuffle(genes):
    g = genes.copy()
    n = len(g)
    if n < 20: return g
    start = random.randint(0, n-20)
    block = g[start:start+20]
    random.shuffle(block)
    return g[:start] + block + g[start+20:]

def generate_permutations(genes):
    return [
        small_permutation(genes),
        block_rotation(genes),
        inner_block_shuffle(genes),
    ]

# ---------------------------------------------------------
# GENERATE ORIGINAL + PERMUTED SAMPLES
# ---------------------------------------------------------

records = []

for cancer_type, group in df.groupby("_primary_disease"):
    print(f"Processing cancer type: {cancer_type}")

    # choose 10 samples from this cancer type
    chosen = group.sample(min(N_PER_TYPE, len(group)), random_state=42)

    for _, row in chosen.iterrows():
        sample_name = row["sample"]
        genes = row["genes"]

        # 1. ORIGINAL version
        new_name = f"{sample_name}_orig"
        records.append((new_name, genes, cancer_type))

        # 2. PERMUTATIONS
        perms = generate_permutations(genes)
        for idx, perm_genes in enumerate(perms):
            perm_name = f"{sample_name}_perm{idx+1}"
            records.append((perm_name, perm_genes, cancer_type))

# ---------------------------------------------------------
# SAVE OUTPUT
# ---------------------------------------------------------

with open(OUTPUT, "w") as f:
    for name, genes, cancer in records:
        f.write(f"{name}: {' '.join(genes)}\n")

print("Saved:", OUTPUT)
print("Total samples (orig + permuted):", len(records))
