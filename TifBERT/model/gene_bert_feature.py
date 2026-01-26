import torch
import torch.nn as nn
from transformers import BertForMaskedLM, BertConfig
from safetensors.torch import load_file
from pathlib import Path

class GeneBertForFeaturePrediction(nn.Module):
    def __init__(self, pretrained_mlm_model_path, gene_feature_dim, freeze_bert=True):
        super().__init__()

        model_path = Path(pretrained_mlm_model_path)
        config = BertConfig.from_pretrained(model_path)
        config.max_position_embeddings = 2048

        # Load model architecture (without weights)
        pretrained_model = BertForMaskedLM(config)

        # If safetensors checkpoint exists, load it
        safetensor_path = model_path / "model.safetensors"
        if safetensor_path.exists():
            print(f"Loading weights from {safetensor_path}")
            state_dict = load_file(str(safetensor_path))
            pretrained_model.load_state_dict(state_dict, strict=False)
            #missing, unexpected = pretrained_model.load_state_dict(state_dict, strict=False)
            #print("Missing keys:", missing)
            #print("Unexpected keys:", unexpected)
        else:
            # fallback to Hugging Face loading if it's a directory or hub model
            print(f"Loading pretrained weights from HF or full model dir: {pretrained_mlm_model_path}")
            pretrained_model = BertForMaskedLM.from_pretrained(pretrained_mlm_model_path)

        # Keep only encoder
        self.bert = pretrained_model.bert

        # Optionally freeze BERT layers
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False

        # New head for feature prediction
        hidden_size = pretrained_model.config.hidden_size
        self.feature_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
            nn.Dropout(pretrained_model.config.hidden_dropout_prob),
            nn.Linear(hidden_size, gene_feature_dim)
        )

    def forward(self, input_ids, attention_mask=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        sequence_output = outputs.last_hidden_state  # (batch, seq_len, hidden)
        feature_predictions = self.feature_head(sequence_output)
        return feature_predictions
