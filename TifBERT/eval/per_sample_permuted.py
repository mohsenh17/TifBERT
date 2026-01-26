import json
from collections import defaultdict, OrderedDict
import numpy as np

def merge_by_gene(jsonl_path, output_path):
    # sample_id → OrderedDict(gene → {preds: [...]})
    storage = defaultdict(lambda: OrderedDict())

    with open(jsonl_path, "r") as f:
        for line in f:
            rec = json.loads(line)

            sid = rec["sample_id"]
            tokens = rec["tokens"]
            preds = rec["predicted_features"]

            sample_map = storage[sid]

            for gene, p in zip(tokens, preds):
                if gene not in sample_map:
                    sample_map[gene] = {"preds": []}

                sample_map[gene]["preds"].append(np.array(p))

    # write merged output
    with open(output_path, "w") as out:
        for sid, gene_map in storage.items():
            merged_tokens = []
            merged_preds = []

            for gene, vals in gene_map.items():
                merged_tokens.append(gene)
                merged_preds.append(
                    np.mean(vals["preds"], axis=0).tolist()
                )

            out_rec = {
                "sample_id": sid,
                "tokens": merged_tokens,
                "predicted_features": merged_preds,
            }
            out.write(json.dumps(out_rec) + "\n")



def create_tsv(jsonl_path, predicted_tsv):
    samples = {}
    all_gene_sets = []

    # Load merged jsonl
    with open(jsonl_path, "r") as f:
        for line in f:
            rec = json.loads(line)
            sid = rec["sample_id"]
            genes = rec["tokens"]
            preds = rec["predicted_features"]

            samples[sid] = {
                "genes": genes,
                "preds": preds,
            }

            all_gene_sets.append(set(genes))

    # intersection of all genes
    common_genes = sorted(set.intersection(*all_gene_sets))

    sample_ids = sorted(samples.keys())

    # ----- WRITE predicted.tsv -----
    with open(predicted_tsv, "w") as out:
        # header
        out.write("gene\t" + "\t".join(sample_ids) + "\n")

        for gene in common_genes:
            row = [gene]
            for sid in sample_ids:
                data = samples[sid]
                idx = data["genes"].index(gene)
                val = data["preds"][idx]
                if isinstance(val, list):
                    val = float(np.mean(val))
                row.append(str(val))
            out.write("\t".join(row) + "\n")


merge_by_gene("outputs/gene_feature_predictions_permuted_6.jsonl", "outputs/gene_feature_predictions_permuted_merged_6.jsonl")
create_tsv(
    "outputs/gene_feature_predictions_permuted_merged_6.jsonl",
    "outputs/predicted_permuted_6.tsv"
)