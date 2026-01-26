import pandas as pd
import random
from tqdm import tqdm

# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------
N_PER_TYPE = 10
OUTPUT = "test_with_permuted_6.txt"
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

def adjacent_swaps(genes, intensity=0.05):
    """
    intensity = fraction of positions to swap (0.05 → swap ~5% of seq)
    """
    g = genes.copy()
    n = len(g)
    num_swaps = int(n * intensity)

    for _ in range(num_swaps):
        i = random.randint(0, n - 2)
        g[i], g[i+1] = g[i+1], g[i]

    return g


def block_rotation(genes, block_fraction=0.33):
    g = genes.copy()
    n = len(g)
    b = int(n * block_fraction)

    

    return g[b:] + g[:b]


def inner_block_shuffle(genes, block_size=300):
    g = genes.copy()
    n = len(g)

    

    start = random.randint(0, n - block_size)
    block = g[start:start + block_size]
    random.shuffle(block)

    return g[:start] + block + g[start + block_size:]

def multi_block_shuffle(genes, block_size=200, num_blocks=4):
    g = genes.copy()
    n = len(g)

    for _ in range(num_blocks):
        if n < block_size:
            break
        start = random.randint(0, n - block_size)
        block = g[start:start + block_size]
        random.shuffle(block)
        g[start:start + block_size] = block

    return g

def window_slide(genes, window=300, shift=30):
    g = genes.copy()
    n = len(g)

    if n < window + shift:
        return g

    start = random.randint(0, n - window - shift)

    # Extract window
    w = g[start:start+window]

    # Remove original
    g = g[:start] + g[start+window:]

    # Insert shifted
    new_pos = start + shift
    return g[:new_pos] + w + g[new_pos:]


def partial_global_shuffle(genes, fraction=0.2):
    """
    Shuffle only a fraction of positions globally.
    """
    g = genes.copy()
    n = len(g)
    k = int(n * fraction)

    idx = list(range(n))
    random.shuffle(idx)
    idx = idx[:k]

    selected = [g[i] for i in idx]
    random.shuffle(selected)

    for i, val in zip(idx, selected):
        g[i] = val

    return g

def generate_permutations(genes):
    return [
        adjacent_swaps(genes),
        block_rotation(genes),
        inner_block_shuffle(genes),
        multi_block_shuffle(genes),
        window_slide(genes),
        partial_global_shuffle(genes),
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
