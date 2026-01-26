import pandas as pd
from collections import defaultdict, Counter
import numpy as np
from tqdm import tqdm

# ------------------------------------------------------
# STEP 1 — Load the "sample: gene1 gene2 ..." file
# ------------------------------------------------------

def load_sequence_file(path):
    """
    Returns a dict:
      sample_id -> list of genes in order
    """
    seqs = {}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split(":")
            if len(parts) != 2:
                continue

            sid = parts[0].strip()
            genes = parts[1].strip().split()
            seqs[sid] = genes

    return seqs

# ------------------------------------------------------
# STEP 2 — Load the clinical TSV
# ------------------------------------------------------

def load_clinical_tsv(path):
    """
    Returns a pandas dataframe with sample metadata.
    """
    return pd.read_csv(path, sep="\t")


# ------------------------------------------------------
# STEP 3 — Merge sequences + clinical metadata
# ------------------------------------------------------

def merge_data(seqs, clinical_df):
    """
    Add gene-order sequences into clinical dataframe.
    Only keep samples present in both datasets.
    """
    samples = []
    for sid, seq in seqs.items():
        if sid in clinical_df['sample'].values:
            row = clinical_df[clinical_df['sample'] == sid].iloc[0].to_dict()
            row["gene_order"] = seq
            samples.append(row)

    merged = pd.DataFrame(samples)
    print(f"Merged {len(merged)} samples out of {len(seqs)} sequences.")
    return merged


# ------------------------------------------------------
# STEP 4 — Chunked Order Analysis (MEMORY EFFICIENT)
# ------------------------------------------------------

def chunk_sequence(seq, window_size=512, stride=256):
    """
    Split a sequence into overlapping chunks.
    """
    chunks = []
    for i in range(0, len(seq), stride):
        chunk = seq[i:i + window_size]
        if len(chunk) > 0:  # Keep even partial chunks
            chunks.append((i, chunk))  # (start_position, genes)
    return chunks


def analyze_gene_order_chunked(merged_df, disease_col="_primary_disease", 
                                window_size=512, stride=256, 
                                analyze_pairwise=False):
    """
    Memory-efficient chunked analysis.
    
    Args:
        merged_df: DataFrame with gene sequences
        disease_col: Column name for disease type
        window_size: Size of analysis window
        stride: Step size between windows
        analyze_pairwise: If True, compute pairwise consistency (memory intensive)
    
    Returns dictionary of analysis results.
    """
    results = {}

    for disease, group in merged_df.groupby(disease_col):
        print(f"\nAnalyzing {disease}...")
        
        sequences = group['gene_order'].tolist()
        
        # Initialize counters
        position_counts = defaultdict(Counter)  # Use defaultdict instead of list
        gene_positions = defaultdict(list)
        
        # Process sequences in chunks
        for seq in tqdm(sequences, desc="Processing sequences"):
            chunks = chunk_sequence(seq, window_size, stride)
            
            for start_pos, chunk in chunks:
                for local_idx, gene in enumerate(chunk):
                    global_pos = start_pos + local_idx
                    
                    # Update position counts (only store non-zero counts)
                    position_counts[global_pos][gene] += 1
                    
                    # Update gene positions for stability calculation
                    gene_positions[gene].append(global_pos)
        
        # Calculate gene stability (using sampled positions to save memory)
        gene_stability = {}
        for gene, pos_list in gene_positions.items():
            # Sample positions if too many (reduce memory for variance calc)
            if len(pos_list) > 1000:
                pos_sample = np.random.choice(pos_list, 1000, replace=False)
                gene_stability[gene] = np.std(pos_sample)
            else:
                gene_stability[gene] = np.std(pos_list)
        
        # Clear gene_positions to free memory
        del gene_positions
        
        # Pairwise consistency (optional, still memory intensive)
        pairwise_consistency = {}
        if analyze_pairwise:
            print("Computing pairwise consistency (this may take time)...")
            pairwise_consistency = compute_pairwise_chunked(
                sequences, window_size, stride
            )
        
        results[disease] = {
            "num_samples": len(sequences),
            "num_chunks_per_sample": len(chunk_sequence(sequences[0], window_size, stride)),
            "position_counts": dict(position_counts),  # Convert to regular dict
            "gene_stability": gene_stability,
            "pairwise_consistency": pairwise_consistency
        }

    return results


def compute_pairwise_chunked(sequences, window_size=512, stride=256, 
                              sample_limit=100):
    """
    Compute pairwise consistency using chunked approach.
    Only analyzes pairs within the same chunk window.
    Samples sequences if too many to reduce memory.
    """
    # Sample sequences if too many
    if len(sequences) > sample_limit:
        sequences = np.random.choice(sequences, sample_limit, replace=False).tolist()
    
    pair_counts = defaultdict(lambda: {'before': 0, 'total': 0})
    
    for seq in tqdm(sequences, desc="Pairwise analysis"):
        chunks = chunk_sequence(seq, window_size, stride)
        
        for start_pos, chunk in chunks:
            # Only analyze pairs within this chunk
            chunk_genes = list(set(chunk))  # Unique genes in chunk
            
            for i, g1 in enumerate(chunk_genes):
                for g2 in chunk_genes[i+1:]:
                    # Find positions in this chunk
                    pos1 = chunk.index(g1)
                    pos2 = chunk.index(g2)
                    
                    pair_counts[(g1, g2)]['total'] += 1
                    if pos1 < pos2:
                        pair_counts[(g1, g2)]['before'] += 1
    
    # Calculate consistency ratios
    pairwise_consistency = {}
    for (g1, g2), counts in pair_counts.items():
        if counts['total'] > 0:
            pairwise_consistency[(g1, g2)] = counts['before'] / counts['total']
    
    return pairwise_consistency


# ------------------------------------------------------
# STEP 5 — Visualization helper functions
# ------------------------------------------------------

def top_genes_by_position(results, cancer_type, top_k=10, position_sample=100):
    """
    Returns a dataframe with top K most frequent genes at sampled positions.
    """
    position_counts = results[cancer_type]["position_counts"]
    
    # Sample positions to reduce output size
    all_positions = sorted(position_counts.keys())
    if len(all_positions) > position_sample:
        sampled_positions = np.linspace(0, len(all_positions)-1, 
                                        position_sample, dtype=int)
        positions_to_show = [all_positions[i] for i in sampled_positions]
    else:
        positions_to_show = all_positions
    
    data = []
    for pos in positions_to_show:
        counter = position_counts[pos]
        for gene, cnt in counter.most_common(top_k):
            data.append({"position": pos, "gene": gene, "count": cnt})

    return pd.DataFrame(data)


def top_stable_genes(results, cancer_type, top_k=20):
    """
    Returns genes with lowest positional variance (most stable ordering).
    """
    stability = results[cancer_type]["gene_stability"]
    sorted_genes = sorted(stability.items(), key=lambda x: x[1])
    return pd.DataFrame(sorted_genes[:top_k], columns=["gene", "std_pos"])


def top_pairwise_consistency(results, cancer_type, threshold=0.9):
    """
    Returns gene pairs that preserve the same order in > threshold fraction of samples.
    """
    pairs = results[cancer_type]["pairwise_consistency"]
    data = [
        {"gene_A": a, "gene_B": b, "consistency": v}
        for (a, b), v in pairs.items() if v >= threshold
    ]
    return pd.DataFrame(data)


# ------------------------------------------------------
# MAIN EXECUTION EXAMPLE
# ------------------------------------------------------

if __name__ == "__main__":

    seq_path = "/home/mohsen/work/yorku/datasets/PANCAN/gene_expression_RNAseq/passages/gene_passage_test.txt"   # sample: g1 g2 ...
    clinical_path = "/home/mohsen/work/yorku/datasets/PANCAN/classification/cancer_type_common_samples_numeric_filtered.tsv"

    # Load files
    seqs = load_sequence_file(seq_path)
    clinical_df = load_clinical_tsv(clinical_path)

    # Merge
    merged_df = merge_data(seqs, clinical_df)

    # Analyze with chunking (set analyze_pairwise=False to save memory)
    results = analyze_gene_order_chunked(
        merged_df, 
        window_size=512, 
        stride=256,
        analyze_pairwise=False  # Set to True only if needed
    )

    # Analyze and save results for each cancer type
    for cancer in results.keys():
        print(f"\n{'='*60}")
        print(f"Cancer Type: {cancer}")
        print(f"{'='*60}")
        print(f"Number of samples: {results[cancer]['num_samples']}")
        print(f"Chunks per sample: {results[cancer]['num_chunks_per_sample']}")
        
        print("\nTop 10 stable genes (lowest positional variance):")
        stable_genes_df = top_stable_genes(results, cancer, top_k=10)
        print(stable_genes_df)
        
        print("\nMost frequent genes per position (sampled):")
        freq_genes_df = top_genes_by_position(results, cancer, top_k=5, position_sample=20)
        print(freq_genes_df.head(20))
        
        if results[cancer]["pairwise_consistency"]:
            print("\nHighly consistent gene order pairs (>0.9):")
            pairwise_df = top_pairwise_consistency(results, cancer, threshold=0.9)
            print(pairwise_df.head(10))
        
        # Optional: Save results to file
        stable_genes_df.to_csv(f"results_{cancer.replace(' ', '_')}_stable_genes.csv", index=False)
        freq_genes_df.to_csv(f"results_{cancer.replace(' ', '_')}_freq_by_position.csv", index=False)
        print(f"\nResults saved for {cancer}")