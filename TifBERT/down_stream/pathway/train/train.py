import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[3]))

from config.load_config import load_config_cancer_type

import json
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.pathway import PathwayMSELoss, create_pathway_model
from dataset import PathwayEmbeddingDataset, pathway_collate_fn
from metrics import compute_mean_pearson, full_evaluation


class PathwayTrainer:
    """
    Trainer for pathway activity regression.
    Mirrors SurvivalTrainer structure exactly:
        train_epoch / validate / save_checkpoint / train
    Primary validation metric: mean sample-wise Pearson correlation (higher = better).
    Analogous to C-index in the survival trainer.
    """

    def __init__(self, model, train_loader, val_loader, config, device='cuda'):
        self.model        = model.to(device)
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.config       = config
        self.device       = device

        self.criterion  = PathwayMSELoss()
        self.optimizer  = optim.AdamW(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config.get('weight_decay', 0.01)
        )
        # ReduceLROnPlateau on mean Pearson — mode='max' mirrors survival trainer
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max',
            factor=0.5,
            patience=config.get('scheduler_patience', 5)
        )

        self.best_pearson  = -1.0
        self.train_losses  = []
        self.val_losses    = []
        self.val_pearsons  = []

        self.output_dir = Path(config['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ── one training epoch ────────────────────────────────────────────────────
    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        all_preds, all_targets = [], []

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch+1}/{self.config['num_epochs']} [Train]"
        )

        for batch in pbar:
            cls_emb  = batch.get('cls',  None)
            mean_emb = batch.get('mean', None)
            targets  = batch['target'].to(self.device)

            if cls_emb  is not None: cls_emb  = cls_emb.to(self.device)
            if mean_emb is not None: mean_emb = mean_emb.to(self.device)

            self.optimizer.zero_grad()
            preds = self.model(cls_emb, mean_emb)          # (B, P)
            loss  = self.criterion(preds, targets)
            loss.backward()

            if self.config.get('clip_grad_norm'):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config['clip_grad_norm']
                )

            self.optimizer.step()

            total_loss += loss.item()
            all_preds.append(preds.detach().cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        preds_np   = np.concatenate(all_preds,   axis=0)
        targets_np = np.concatenate(all_targets, axis=0)
        pearson    = compute_mean_pearson(preds_np, targets_np)
        return total_loss / len(self.train_loader), pearson

    # ── validation ────────────────────────────────────────────────────────────
    @torch.no_grad()
    def validate(self, epoch):
        self.model.eval()
        total_loss = 0
        all_preds, all_targets, all_ids = [], [], []

        pbar = tqdm(
            self.val_loader,
            desc=f"Epoch {epoch+1}/{self.config['num_epochs']} [Val]"
        )

        for batch in pbar:
            cls_emb  = batch.get('cls',  None)
            mean_emb = batch.get('mean', None)
            targets  = batch['target'].to(self.device)

            if cls_emb  is not None: cls_emb  = cls_emb.to(self.device)
            if mean_emb is not None: mean_emb = mean_emb.to(self.device)

            preds = self.model(cls_emb, mean_emb)
            loss  = self.criterion(preds, targets)

            total_loss += loss.item()
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            all_ids.extend(batch['sample_id'])
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        preds_np   = np.concatenate(all_preds,   axis=0)
        targets_np = np.concatenate(all_targets, axis=0)
        pearson    = compute_mean_pearson(preds_np, targets_np)
        avg_loss   = total_loss / len(self.val_loader)
        return avg_loss, pearson, preds_np, targets_np, all_ids

    # ── checkpoint ────────────────────────────────────────────────────────────
    def save_checkpoint(self, epoch, metrics, is_best=False):
        ckpt = {
            'epoch'               : epoch,
            'model_state_dict'    : self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics'             : metrics,
            'config'              : self.config,
        }
        torch.save(ckpt, self.output_dir / 'last_checkpoint.pt')
        if is_best:
            torch.save(ckpt, self.output_dir / 'best_checkpoint.pt')
            print(f"  ✓ New best val Pearson: {metrics['val_pearson']:.4f}")

    # ── main training loop ────────────────────────────────────────────────────
    def train(self):
        print(f"\n{'='*70}")
        print(f"Pathway Regression Training")
        print(f"Epochs      : {self.config['num_epochs']}")
        print(f"Pathways    : {self.config['num_pathways']}")
        print(f"Output      : {self.output_dir}")
        print(f"{'='*70}")

        for epoch in range(self.config['num_epochs']):
            train_loss, train_pearson = self.train_epoch(epoch)
            val_loss, val_pearson, _, _, _ = self.validate(epoch)

            self.scheduler.step(val_pearson)
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_pearsons.append(val_pearson)

            print(f"\nEpoch {epoch+1}/{self.config['num_epochs']}:")
            print(f"  Train  loss={train_loss:.4f}  Pearson={train_pearson:.4f}")
            print(f"  Val    loss={val_loss:.4f}  Pearson={val_pearson:.4f}")

            is_best = val_pearson > self.best_pearson
            if is_best:
                self.best_pearson = val_pearson

            self.save_checkpoint(epoch, {
                'train_loss'    : train_loss,
                'train_pearson' : train_pearson,
                'val_loss'      : val_loss,
                'val_pearson'   : val_pearson,
            }, is_best)
            print("=" * 70)

        print(f"\n✓ Training complete. Best Val Pearson: {self.best_pearson:.4f}")


def main(args=None):

    if args:
        config = load_config_cancer_type(args)
    else:
        config = load_config_cancer_type()

    # === Paths ===
    train_embeddings_dir = config['paths']['embeddings']['train']
    val_embeddings_dir   = config['paths']['embeddings']['val']
    output_dir           = config['paths']['checkpoint_dir']
    targets_path         = config['paths']['pathway_targets']
    train_manifest       = config['paths'].get('pathway_train_manifest', None)
    val_manifest         = config['paths'].get('pathway_val_manifest',   None)

    # === Training parameters ===
    batch_size        = config['classifier']['batch_size']
    num_epochs        = config['classifier']['num_epochs']
    learning_rate     = config['classifier']['learning_rate']
    weight_decay      = config['classifier'].get('weight_decay',       0.01)
    clip_grad_norm    = config['classifier'].get('clip_grad_norm',      1.0)
    scheduler_patience= config['classifier'].get('scheduler_patience',    5)
    num_workers       = config['classifier'].get('num_workers',           4)

    # === Model parameters ===
    train_config = {
        'output_dir'      : output_dir,
        'num_epochs'      : num_epochs,
        'batch_size'      : batch_size,
        'learning_rate'   : learning_rate,
        'weight_decay'    : weight_decay,
        'clip_grad_norm'  : clip_grad_norm,
        'scheduler_patience': scheduler_patience,
        'num_workers'     : num_workers,
        'embedding_dim'   : config['classifier']['embedding_dim'],
        'num_pathways'    : config['classifier']['num_pathways'],
        'hidden_dims'     : config['classifier']['hidden_dims'],
        'expansion_dim'   : config['classifier'].get('expansion_dim', 1024),
        'dropout'         : config['classifier']['dropout'],
        'aggregation'     : config['classifier']['aggregation'],
        'use_cls'         : config['classifier'].get('use_cls',  True),
        'use_mean'        : config['classifier'].get('use_mean', True),
        'max_windows'     : config['classifier'].get('max_windows', 40),
    }

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    train_ds = PathwayEmbeddingDataset(
        embeddings_dir = train_embeddings_dir,
        targets_path   = targets_path,
        use_cls        = train_config['use_cls'],
        use_mean       = train_config['use_mean'],
        max_windows    = train_config['max_windows'],
        manifest_path  = train_manifest,
    )
    val_ds = PathwayEmbeddingDataset(
        embeddings_dir = val_embeddings_dir,
        targets_path   = targets_path,
        use_cls        = train_config['use_cls'],
        use_mean       = train_config['use_mean'],
        max_windows    = train_config['max_windows'],
        manifest_path  = val_manifest,
    )

    # Sync num_pathways from the actual dataset in case config differs
    train_config['num_pathways'] = train_ds.num_pathways

    train_loader = DataLoader(
        train_ds,
        batch_size  = train_config['batch_size'],
        shuffle     = True,
        collate_fn  = pathway_collate_fn,
        num_workers = train_config['num_workers'],
        pin_memory  = (device == 'cuda'),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = train_config['batch_size'],
        shuffle     = False,
        collate_fn  = pathway_collate_fn,
        num_workers = train_config['num_workers'],
        pin_memory  = (device == 'cuda'),
    )

    model = create_pathway_model(train_config)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    trainer = PathwayTrainer(model, train_loader, val_loader, train_config, device)
    trainer.train()


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
