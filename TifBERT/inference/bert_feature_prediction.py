import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from transformers import BertTokenizerFast, BertConfig
from safetensors.torch import load_file
from model.gene_bert_feature import GeneBertForFeaturePrediction
import json
from tqdm import tqdm


class GeneBertFeatureInferencer:
    def __init__(self, checkpoint_dir, gene_feature_dim, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        checkpoint_dir = Path(checkpoint_dir)
        config_path = checkpoint_dir / "config.json"
        safetensor_path = checkpoint_dir / "model.safetensors"

        # --- Load config ---
        with open(config_path, "r") as f:
            config_dict = json.load(f)
        config = BertConfig.from_dict(config_dict)

        # --- Initialize model ---
        self.model = GeneBertForFeaturePrediction(
            pretrained_mlm_model_path=checkpoint_dir,
            gene_feature_dim=gene_feature_dim,
            freeze_bert=False  # during inference, doesn't matter but keep False to allow normal forward
        )

        # --- Load weights ---
        print(f"Loading checkpoint from {safetensor_path}")
        state_dict = load_file(str(safetensor_path))
        new_state_dict = {k.replace("base_model.", ""): v for k, v in state_dict.items()}

        missing, unexpected = self.model.load_state_dict(new_state_dict, strict=False)
        print("Missing keys:", missing)
        print("Unexpected keys:", unexpected)


        self.model.to(self.device)
        self.model.eval()
        print("✓ Model loaded successfully")

    def predict_features(self, gene_tokens, tokenizer, max_length=512):
        """
        Predicts per-token feature vectors for a sequence of gene tokens.
        """
        encoded = tokenizer(
            " ".join(gene_tokens),
            add_special_tokens=True,
            return_tensors="pt",
            truncation=True,
            max_length=max_length
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"]
            )  # (batch, seq_len, feature_dim)
        #print("wwww", outputs.shape)
        feature_vectors = outputs[0].cpu().numpy()  # for first (and only) sample
        tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])
        return tokens, feature_vectors


def infer_file(input_path, output_path, checkpoint_dir, tokenizer_path, gene_feature_dim=5):
    """
    Reads a file where each line is `sample_id: gene1 gene2 gene3 ...`
    Predicts features for each gene and saves to a JSON lines file.
    """
    tokenizer = BertTokenizerFast.from_pretrained(tokenizer_path)
    inferencer = GeneBertFeatureInferencer(checkpoint_dir, gene_feature_dim)

    with open(input_path, "r") as f:
        lines = f.readlines()

    results = []
    for line in tqdm(lines, desc="Inferring features"):
        line = line.strip()
        if not line or ":" not in line:
            continue
        sample_id, genes_str = line.split(":", 1)
        gene_tokens = genes_str.strip().split()

        tokens, features = inferencer.predict_features(gene_tokens, tokenizer)
        results.append({
            "sample_id": sample_id,
            "tokens": tokens,
            "predicted_features": features.tolist()
        })
        #break

    import json
    with open(output_path, "w") as f:
        for r in results:
            json.dump(r, f)
            f.write("\n")

    print(f"✓ Features saved to {output_path}")


def main(args=None):
    from config.load_config import load_config
    config = load_config(args) if args else load_config()

    tokenizer_path = config["paths"]["bert_tokenizer"]
    checkpoint_dir = "/home/mohsen/work/yorku/bulkGeneFormer/bulkGeneFormer/weights/bulkGeneFormer_feature_512_v2/final_model/"
    input_path = "/home/mohsen/work/yorku/datasets/PANCAN/gene_expression_RNAseq/passages_with_sampleID_512/sub_gene_passage_test_with_permuted_6_chunked.txt"
    output_path = "outputs/gene_feature_predictions_permuted_6.jsonl"

    infer_file(
        input_path=input_path,
        output_path=output_path,
        checkpoint_dir=checkpoint_dir,
        tokenizer_path=tokenizer_path,
        gene_feature_dim=1,
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)
