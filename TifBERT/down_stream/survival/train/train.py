import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[3]))


from config.load_config import load_config_cancer_type

import json
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from models.survival import SurvivalModel, CoxPHLoss, create_survival_model
from dataset import SurvivalEmbeddingDataset, survival_collate_fn, ENDPOINTS
from metrics import full_evaluation, compute_cindex



class SurvivalTrainer:
    """
    Mirrors your existing Trainer class structure exactly.
    Handles one survival endpoint at a time.
    """

    def __init__(self, model, train_loader, val_loader, config, device='cuda'):
        self.model       = model.to(device)
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.config      = config
        self.device      = device
        self.endpoint    = config['endpoint']

        self.criterion   = CoxPHLoss()
        self.optimizer   = optim.AdamW(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config.get('weight_decay', 0.01)
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max',      # maximise C-index
            factor=0.5,
            patience=config.get('scheduler_patience', 5)
        )

        self.best_cindex = 0.0
        self.train_losses, self.val_losses, self.val_cindices = [], [], []

        self.output_dir = Path(config['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ── one training epoch ────────────────────────────────────────────────────
    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        all_risks, all_times, all_events = [], [], []

        pbar = tqdm(self.train_loader,
                    desc=f"Epoch {epoch+1}/{self.config['num_epochs']} [{self.endpoint}|Train]")

        for batch in pbar:
            cls_emb  = batch.get('cls',  None)
            mean_emb = batch.get('mean', None)
            times    = batch['time'].to(self.device)
            events   = batch['event'].to(self.device)

            if cls_emb  is not None: cls_emb  = cls_emb.to(self.device)
            if mean_emb is not None: mean_emb = mean_emb.to(self.device)

            self.optimizer.zero_grad()
            log_risk = self.model(cls_emb, mean_emb)
            loss     = self.criterion(log_risk, times, events)
            loss.backward()

            if self.config.get('clip_grad_norm'):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config['clip_grad_norm']
                )

            self.optimizer.step()

            total_loss += loss.item()
            all_risks.append(log_risk.detach().cpu())
            all_times.append(times.cpu())
            all_events.append(events.cpu())
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        risks  = torch.cat(all_risks).numpy()
        times  = torch.cat(all_times).numpy()
        events = torch.cat(all_events).numpy()
        ci     = compute_cindex(risks, times, events)
        return total_loss / len(self.train_loader), ci

    # ── validation ────────────────────────────────────────────────────────────
    @torch.no_grad()
    def validate(self, epoch):
        self.model.eval()
        total_loss = 0
        all_risks, all_times, all_events, all_ids = [], [], [], []

        pbar = tqdm(self.val_loader,
                    desc=f"Epoch {epoch+1}/{self.config['num_epochs']} [{self.endpoint}|Val]")

        for batch in pbar:
            cls_emb  = batch.get('cls',  None)
            mean_emb = batch.get('mean', None)
            times    = batch['time'].to(self.device)
            events   = batch['event'].to(self.device)

            if cls_emb  is not None: cls_emb  = cls_emb.to(self.device)
            if mean_emb is not None: mean_emb = mean_emb.to(self.device)

            log_risk = self.model(cls_emb, mean_emb)
            loss     = self.criterion(log_risk, times, events)

            total_loss += loss.item()
            all_risks.append(log_risk.cpu())
            all_times.append(times.cpu())
            all_events.append(events.cpu())
            all_ids.extend(batch['sample_id'])
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        risks  = torch.cat(all_risks).numpy()
        times  = torch.cat(all_times).numpy()
        events = torch.cat(all_events).numpy()
        ci     = compute_cindex(risks, times, events)
        return total_loss / len(self.val_loader), ci, risks, times, events, all_ids

    # ── checkpoint ────────────────────────────────────────────────────────────
    def save_checkpoint(self, epoch, metrics, is_best=False):
        ckpt = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config,
        }
        torch.save(ckpt, self.output_dir / 'last_checkpoint.pt')
        if is_best:
            torch.save(ckpt, self.output_dir / 'best_checkpoint.pt')
            print(f"  ✓ New best C-index: {metrics['val_cindex']:.4f}")

    # ── main training loop ────────────────────────────────────────────────────
    def train(self):
        print(f"\n{'='*70}")
        print(f"Training endpoint: {self.endpoint}")
        print(f"Epochs: {self.config['num_epochs']} | Output: {self.output_dir}")
        print(f"{'='*70}")

        for epoch in range(self.config['num_epochs']):
            train_loss, train_ci = self.train_epoch(epoch)
            val_loss, val_ci, val_risks, val_times, val_events, _ = self.validate(epoch)

            self.scheduler.step(val_ci)
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_cindices.append(val_ci)

            print(f"\nEpoch {epoch+1}/{self.config['num_epochs']} [{self.endpoint}]:")
            print(f"  Train  loss={train_loss:.4f}  C-index={train_ci:.4f}")
            print(f"  Val    loss={val_loss:.4f}  C-index={val_ci:.4f}")

            is_best = val_ci > self.best_cindex
            if is_best:
                self.best_cindex = val_ci

            self.save_checkpoint(epoch, {
                'train_loss': train_loss, 'train_cindex': train_ci,
                'val_loss': val_loss, 'val_cindex': val_ci
            }, is_best)
            print("="*70)

        print(f"\n✓ Training complete. Best Val C-index [{self.endpoint}]: {self.best_cindex:.4f}")


def main(args=None):

    if args:
        config = load_config_cancer_type(args)
    else:
        config = load_config_cancer_type()
    
    # === Paths ===
    train_embeddings_dir = config['paths']['embeddings']['train']
    val_embeddings_dir = config['paths']['embeddings']['val']
    output_dir = config['paths']['checkpoint_dir']

    survival_train_manifest = config['paths']['survival_train_manifest']
    survival_val_manifest = config['paths']['survival_val_manifest']
    survival_test_manifest = config['paths']['survival_test_manifest']

    # === Training parameters ===
    batch_size = config['classifier']['batch_size']
    num_epochs = config['classifier']['num_epochs']
    learning_rate = config['classifier']['learning_rate']
    weight_decay = config['classifier'].get('weight_decay', 0.01)
    clip_grad_norm = config['classifier'].get('clip_grad_norm', 1.0)
    scheduler_patience = config['classifier'].get('scheduler_patience', 5)
    num_workers = config['classifier'].get('num_workers', 4)
    
    # === Model parameters ===
    endpoint = config['classifier']['endpoint']
    embedding_dim = config['classifier']['embedding_dim']
    hidden_dims = config['classifier']['hidden_dims']
    dropout = config['classifier']['dropout']
    aggregation = config['classifier']['aggregation']
    use_cls = config['classifier'].get('use_cls', True)
    use_mean = config['classifier'].get('use_mean', True)
    max_windows = config['classifier'].get('max_windows', 40)
    
    # Create training config dict
    train_config = {
        'endpoint': endpoint,        # OS | PFI | DSS | DFI
        'batch_size': batch_size,
        'num_epochs': num_epochs,
        'learning_rate': learning_rate,
        'weight_decay': weight_decay,
        'clip_grad_norm': clip_grad_norm,
        'scheduler_patience': scheduler_patience,
        'output_dir': output_dir,
        'embedding_dim': embedding_dim,
        'hidden_dims': hidden_dims,
        'dropout': dropout,
        'aggregation': aggregation,
        'use_cls': use_cls,
        'use_mean': use_mean,
        'max_windows': max_windows,
        'num_workers': num_workers
    }
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    train_ds = SurvivalEmbeddingDataset(
        embeddings_dir = train_embeddings_dir,
        endpoint       = train_config['endpoint'],
        manifest_path  = survival_train_manifest,
    )
    val_ds = SurvivalEmbeddingDataset(
        embeddings_dir = val_embeddings_dir,
        endpoint       = train_config['endpoint'],
        manifest_path  = survival_val_manifest,
    )

    train_loader = DataLoader(
        train_ds, batch_size=train_config['batch_size'], shuffle=True,
        collate_fn=survival_collate_fn,
        num_workers=train_config['num_workers'],
        pin_memory=(device == 'cuda')
    )
    val_loader = DataLoader(
        val_ds, batch_size=train_config['batch_size'], shuffle=False,
        collate_fn=survival_collate_fn,
        num_workers=train_config['num_workers'],
        pin_memory=(device == 'cuda')
    )

    model = create_survival_model(train_config)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    trainer = SurvivalTrainer(model, train_loader, val_loader, train_config, device)

    trainer.train()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)