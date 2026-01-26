import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from transformers import Trainer, TrainingArguments
from model.gene_bert_feature import GeneBertForFeaturePrediction
from model.dataset import GeneBERTExtendedDataset
from config.load_config import load_config
from transformers import TrainerCallback

class LogPredictionsCallback(TrainerCallback):
    def __init__(self, trainer_ref, dataset, tokenizer=None, every_n_epochs=1, num_genes=10):
        self.trainer_ref = trainer_ref
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.every_n_epochs = every_n_epochs
        self.num_genes = num_genes

    def on_epoch_end(self, args, state, control, **kwargs):
        epoch = int(state.epoch)
        if epoch % self.every_n_epochs != 0:
            return

        model = self.trainer_ref.model
        model.eval()

        with torch.no_grad():
            # Take first sample from the training dataset
            sample = self.dataset[0]
            device = next(model.parameters()).device

            def to_tensor(x):
                if not isinstance(x, torch.Tensor):
                    x = torch.tensor(x)
                return x.to(device)

            input_ids = to_tensor(sample["input_ids"]).unsqueeze(0)
            attention_mask = to_tensor(sample["attention_mask"]).unsqueeze(0)
            gene_features = to_tensor(sample["gene_features"])
            labels = gene_features[:, 0].unsqueeze(-1).unsqueeze(0)

            preds = model.base_model(input_ids, attention_mask)
            preds = preds[0, :self.num_genes, 0].cpu().numpy()
            labels = labels[0, :self.num_genes, 0].cpu().numpy()

        print(f"\n📘 Epoch {epoch}: First {self.num_genes} gene predictions vs labels:")
        for i, (p, l) in enumerate(zip(preds, labels)):
            print(f"  Gene {i:02d}: pred={p:.4f}, label={l:.4f}")
        print("-" * 50)


def main(args=None):
    # === Load configuration ===
    if args:
        config = load_config(args)
    else:
        config = load_config()

    # === Paths ===
    tokenizer_path = config['paths']['bert_tokenizer']
    train_path = config['paths']['gene_passage']['gene_passage_test_chunked']
    val_path = config['paths']['gene_passage']['gene_passage_val_chunked']
    pretrained_mlm_path = config['paths']['pretrained_mlm_model']
    feature_matrix_path = config['paths']['gene_expression_tensor']

    output_dir = config['training']['checkpoint_dir']
    output_model_path = config['paths']['pretrained_mlm_model']
    batch_size = config['training']['batch_size']
    num_epochs = config['training']['num_epochs']
    max_length = config['training']['max_length']
    gene_feature_dim = 5 #config['model']['gene_feature_dim']

    # === Dataset ===
    dataset_builder = GeneBERTExtendedDataset(tokenizer_path, train_path, 
                                              val_path, feature_matrix_path, max_length=max_length)
    train_ds, val_ds = dataset_builder.get_datasets()
    sample = train_ds[0]
    tokenizer = dataset_builder.get_tokenizer()

    # === CRITICAL FIX: Remove any format restrictions ===
    # If the dataset is a Hugging Face Dataset object, reset its format
    # to ensure all columns are preserved
    if hasattr(train_ds, 'reset_format'):
        train_ds.reset_format()
        val_ds.reset_format()
        print("✅ Dataset format reset - all columns will be preserved")
    
    # Verify the fix worked
    print("Verifying dataset keys after format reset:", train_ds[0].keys())

    # === Model ===
    model = GeneBertForFeaturePrediction(
        pretrained_mlm_model_path=pretrained_mlm_path,
        gene_feature_dim=1,
        freeze_bert=config['training'].get('freeze_bert', True)
    )

    # === Define loss inside model forward (required for Hugging Face Trainer) ===
    """orig_forward = model.forward

    def forward_with_loss(input_ids, attention_mask=None, labels=None):
        preds = orig_forward(input_ids, attention_mask)
        loss = None
        if labels is not None:
            loss_fct = nn.MSELoss()
            loss = loss_fct(preds, labels)
        return {"loss": loss, "logits": preds}

    model.forward = forward_with_loss
    """
    class ModelWithLoss(nn.Module):
        def __init__(self, base_model):
            super().__init__()
            self.base_model = base_model
            self.loss_fct = nn.MSELoss()
        
        def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
            # Get predictions from base model
            preds = self.base_model(input_ids, attention_mask)
            # Compute loss if labels provided
            loss = self.loss_fct(preds, labels)
            
            # Return in the format Trainer expects
            from transformers.modeling_outputs import SequenceClassifierOutput
            return SequenceClassifierOutput(
                loss=loss,
                logits=preds,
            )

    # Wrap the model
    model = ModelWithLoss(model)
    # === Custom collator ===
    def feature_collator(batch):
        """
        Custom collator to batch feature prediction samples.
        Each item should contain:
          - input_ids
          - attention_mask
          - gene_features (target tensor)
        """
          # Debug: print keys from first batch
        if not hasattr(feature_collator, '_printed'):
            print("Batch item keys:", batch[0].keys())
            feature_collator._printed = True
        
        # Convert to tensors properly
        input_ids = torch.stack([
            b['input_ids'] if isinstance(b['input_ids'], torch.Tensor) 
            else torch.tensor(b['input_ids']) 
            for b in batch
        ])
        attention_mask = torch.stack([
            b['attention_mask'] if isinstance(b['attention_mask'], torch.Tensor) 
            else torch.tensor(b['attention_mask']) 
            for b in batch
        ])
        

        # Handle gene_features - try both possible key names
        labels = torch.stack([
            b['gene_features'][:,0].unsqueeze(-1) if isinstance(b['gene_features'], torch.Tensor) 
            else torch.tensor(b['gene_features'])[:,0].unsqueeze(-1)
            for b in batch
        ])
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }

    # === Training setup ===
    training_args = TrainingArguments(
        disable_tqdm=False,
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=num_epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=1,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=2e-5,
        max_grad_norm=0.5,
        report_to="none",
        # IMPORTANT: Tell Trainer not to remove unused columns
        remove_unused_columns=False,
    )

    # === Trainer ===
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=feature_collator,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )
    trainer.add_callback(LogPredictionsCallback(trainer, train_ds))

    # === Train & Save ===
    trainer.train()
    trainer.save_model(output_model_path)
    print(f"✅ Feature-only model saved to {output_model_path}")


if __name__ == "__main__":
    import socket
    print("My hostname:", socket.gethostname())
    print("My IP:", socket.gethostbyname(socket.gethostname()))
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)