import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from transformers import BertTokenizerFast, BertConfig
from safetensors.torch import load_file
from model.gene_bert_feature import GeneBertForFeaturePrediction
import json
from tqdm import tqdm
import numpy as np


class GeneBertFeatureInferencer:
    def __init__(self, checkpoint_dir, gene_feature_dim, feature_matrix_path, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_pt = torch.load(feature_matrix_path)
        self.gene2idx = {gene: idx for idx, gene in enumerate(self.feature_pt["gene_names"])}
        self.sample2idx = {sample: idx for idx, sample in enumerate(self.feature_pt["sample_names"])}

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

    def predict_features(self, sample_id, gene_tokens, tokenizer, max_length=512):
        encoded = tokenizer(
            " ".join(gene_tokens),
            add_special_tokens=True,
            return_tensors="pt",
            truncation=True,
            max_length=max_length
        ).to(self.device)

        with torch.no_grad():
            preds = self.model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"]
            )

        pred_features = preds[0].cpu().numpy()
        tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])
        
        # Get ground-truth features
        true_features = self.get_true_features(sample_id, tokens, max_length=max_length)

        return tokens, pred_features, true_features
    
    def get_true_features(self, sample_id, gene_tokens, max_length=512):
        sample_idx = self.sample2idx.get(sample_id)
        feature_dim = self.feature_pt['tensor'].shape[2]

        true_feat = np.zeros((max_length, 1), dtype=np.float32)
        CLS_FEATURES = np.full(feature_dim, -1.0, dtype=np.float32)  # All -1s
        SEP_FEATURES = np.full(feature_dim, -2.0, dtype=np.float32)  # All -2s  
        PAD_FEATURES = np.full(feature_dim, -3.0, dtype=np.float32)  # All -3s
        UNK_FEATURES = np.full(feature_dim, -4.0, dtype=np.float32)  # All -4s for unknown genes

        for i, gene in enumerate(gene_tokens[:max_length]):
            gene_idx = self.gene2idx.get(gene)
            if gene_idx is not None and sample_idx is not None:
                true_feat[i] = self.feature_pt['tensor'][gene_idx, sample_idx][0].numpy()
            elif gene == ("[CLS]"):
                true_feat[i] = -1.0
            elif gene == ("[SEP]"):
                true_feat[i] = -2.0
            elif gene == ("[PAD]"):
                true_feat[i] = -3.0
            else:
                true_feat[i] = -4.0
        return true_feat


def infer_file(input_path, output_path, checkpoint_dir, tokenizer_path, gene_feature_dim=5, feature_matrix_path=None):
    """
    Reads a file where each line is `sample_id: gene1 gene2 gene3 ...`
    Predicts features for each gene and saves to a JSON lines file.
    """
    tokenizer = BertTokenizerFast.from_pretrained(tokenizer_path)
    inferencer = GeneBertFeatureInferencer(checkpoint_dir, gene_feature_dim, feature_matrix_path)

    with open(input_path, "r") as f:
        lines = f.readlines()

    results = []
    for line in tqdm(lines, desc="Inferring features"):
        line = line.strip()
        if not line or ":" not in line:
            continue
        sample_id, genes_str = line.split(":", 1)
        gene_tokens = genes_str.strip().split()

        tokens, pred, true = inferencer.predict_features(sample_id, gene_tokens, tokenizer)

        results.append({
            "sample_id": sample_id,
            "tokens": tokens,
            "predicted_features": pred.tolist(),
            "true_features": true.tolist()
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
    #checkpoint_dir = "/home/mohsen/work/yorku/bulkGeneFormer/bulkGeneFormer/weights/bulkGeneFormer_feature_512_v2/final_model/"
    checkpoint_dir = "/home/mohsen/work/yorku/bulkGeneFormer/bulkGeneFormer/weights/bulkGeneFormer_xl_feature_512_v3/checkpoints/checkpoint-106108"
    input_path = config["paths"]["gene_passage_sample_chunked"]
    output_path = "GTEx_outputs/gene_feature_predictions.jsonl"
    feature_matrix_path = config['paths']['gene_expression_tensor']

    infer_file(
        input_path=input_path,
        output_path=output_path,
        checkpoint_dir=checkpoint_dir,
        tokenizer_path=tokenizer_path,
        gene_feature_dim=1,
        feature_matrix_path=feature_matrix_path,
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)
