import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[3]))
#print(Path(__file__).resolve().parents[3])
#exit(0)  # Remove this line to run the training script

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from models.cancer_type_classifier import CancerTypeClassifier, create_model
from dataset import CancerEmbeddingDataset, collate_fn
from config.load_config import load_config_cancer_type


class Trainer:
    def __init__(self, model, train_loader, val_loader, config, device='cuda'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # Loss and optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config.get('weight_decay', 0.01)
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=config.get('scheduler_patience', 5),
            #verbose=True
        )
        
        # Tracking
        self.best_val_acc = 0.0
        self.best_val_f1 = 0.0
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        self.val_f1_scores = []
        
        # Output directory
        self.output_dir = Path(config['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.config['num_epochs']} [Train]")
        
        for batch in pbar:
            # Move to device
            cls_emb = batch.get('cls', None)
            mean_emb = batch.get('mean', None)
            labels = batch['labels'].to(self.device)
            
            if cls_emb is not None:
                cls_emb = cls_emb.to(self.device)
            if mean_emb is not None:
                mean_emb = mean_emb.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            logits = self.model(cls_emb, mean_emb)
            loss = self.criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.get('clip_grad_norm', None):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['clip_grad_norm']
                )
            
            self.optimizer.step()
            
            # Track metrics
            total_loss += loss.item()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            
            # Update progress bar
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        
        return avg_loss, accuracy, f1
    
    @torch.no_grad()
    def validate(self, epoch):
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        all_sample_ids = []
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch+1}/{self.config['num_epochs']} [Val]")
        
        for batch in pbar:
            # Move to device
            cls_emb = batch.get('cls', None)
            mean_emb = batch.get('mean', None)
            labels = batch['labels'].to(self.device)
            sample_ids = batch['sample_ids']
            
            if cls_emb is not None:
                cls_emb = cls_emb.to(self.device)
            if mean_emb is not None:
                mean_emb = mean_emb.to(self.device)
            
            # Forward pass
            logits = self.model(cls_emb, mean_emb)
            loss = self.criterion(logits, labels)
            
            # Track metrics
            total_loss += loss.item()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            all_sample_ids.extend(sample_ids)
            
            # Update progress bar
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        
        return avg_loss, accuracy, f1, all_preds, all_labels, all_sample_ids
    
    def save_checkpoint(self, epoch, metrics, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'config': self.config
        }
        
        # Save last checkpoint
        checkpoint_path = self.output_dir / 'last_checkpoint.pt'
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.output_dir / 'best_checkpoint.pt'
            torch.save(checkpoint, best_path)
            print(f"✓ Saved best model with val_acc={metrics['val_acc']:.4f}, val_f1={metrics['val_f1']:.4f}")
    
    def plot_training_history(self):
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs = range(1, len(self.train_losses) + 1)
        
        # Plot losses
        axes[0, 0].plot(epochs, self.train_losses, label='Train Loss', marker='o')
        axes[0, 0].plot(epochs, self.val_losses, label='Val Loss', marker='o')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Plot accuracy
        axes[0, 1].plot(epochs, self.val_accuracies, label='Val Accuracy', marker='o', color='green')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Validation Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Plot F1 score
        axes[1, 0].plot(epochs, self.val_f1_scores, label='Val F1 Score', marker='o', color='orange')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].set_title('Validation F1 Score (Weighted)')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Plot summary
        axes[1, 1].text(0.5, 0.5, f"Best Val Accuracy: {self.best_val_acc:.4f}\nBest Val F1: {self.best_val_f1:.4f}",
                       ha='center', va='center', fontsize=14, transform=axes[1, 1].transAxes)
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'training_history.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def save_confusion_matrix(self, y_true, y_pred, epoch):
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=False, fmt='d', cmap='Blues', cbar=True)
        plt.title(f'Confusion Matrix (Epoch {epoch+1})')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(self.output_dir / f'confusion_matrix_epoch_{epoch+1}.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def train(self):
        print(f"\nStarting training for {self.config['num_epochs']} epochs")
        print(f"Output directory: {self.output_dir}")
        print("="*80)
        
        for epoch in range(self.config['num_epochs']):
            # Train
            train_loss, train_acc, train_f1 = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_acc, val_f1, val_preds, val_labels, val_sample_ids = self.validate(epoch)
            
            # Update scheduler
            self.scheduler.step(val_acc)
            
            # Track metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)
            self.val_f1_scores.append(val_f1)
            
            # Print epoch summary
            print(f"\nEpoch {epoch+1}/{self.config['num_epochs']}:")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Train F1: {train_f1:.4f}")
            print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")
            
            # Check if best model
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                self.best_val_f1 = val_f1
            
            # Save checkpoint
            metrics = {
                'train_loss': train_loss,
                'train_acc': train_acc,
                'train_f1': train_f1,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'val_f1': val_f1
            }
            self.save_checkpoint(epoch, metrics, is_best)
            
            # Save confusion matrix every 10 epochs or last epoch
            if (epoch + 1) % 10 == 0 or epoch == self.config['num_epochs'] - 1:
                self.save_confusion_matrix(val_labels, val_preds, epoch)
            
            # Save training history plot
            self.plot_training_history()
            
            print("="*80)
        
        print(f"\n✓ Training completed!")
        print(f"Best validation accuracy: {self.best_val_acc:.4f}")
        print(f"Best validation F1 score: {self.best_val_f1:.4f}")
        
        # Save final classification report
        checkpoint = torch.load(self.output_dir / 'best_checkpoint.pt', weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        _, _, _, val_preds, val_labels, _ = self.validate(epoch=-1)
        
        report = classification_report(val_labels, val_preds, output_dict=True)
        with open(self.output_dir / 'classification_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\n✓ Saved classification report to {self.output_dir / 'classification_report.json'}")


def main(args=None):
    # Load config
    if args:
        config = load_config_cancer_type(args)
    else:
        config = load_config_cancer_type()
    
    # === Paths ===
    train_embeddings_dir = config['paths']['embeddings']['train']
    val_embeddings_dir = config['paths']['embeddings']['val']
    output_dir = config['paths']['checkpoint_dir']
    
    # === Training parameters ===
    batch_size = config['classifier']['batch_size']
    num_epochs = config['classifier']['num_epochs']
    learning_rate = config['classifier']['learning_rate']
    weight_decay = config['classifier'].get('weight_decay', 0.01)
    clip_grad_norm = config['classifier'].get('clip_grad_norm', 1.0)
    scheduler_patience = config['classifier'].get('scheduler_patience', 5)
    num_workers = config['classifier'].get('num_workers', 4)
    
    # === Model parameters ===
    embedding_dim = config['classifier']['embedding_dim']
    num_classes = config['classifier']['num_classes']
    hidden_dims = config['classifier']['hidden_dims']
    dropout = config['classifier']['dropout']
    aggregation = config['classifier']['aggregation']
    use_cls = config['classifier'].get('use_cls', True)
    use_mean = config['classifier'].get('use_mean', True)
    max_windows = config['classifier'].get('max_windows', 40)
    
    # Create training config dict
    train_config = {
        'batch_size': batch_size,
        'num_epochs': num_epochs,
        'learning_rate': learning_rate,
        'weight_decay': weight_decay,
        'clip_grad_norm': clip_grad_norm,
        'scheduler_patience': scheduler_patience,
        'output_dir': output_dir,
        'embedding_dim': embedding_dim,
        'num_classes': num_classes,
        'hidden_dims': hidden_dims,
        'dropout': dropout,
        'aggregation': aggregation,
        'use_cls': use_cls,
        'use_mean': use_mean,
        'max_windows': max_windows
    }
    
    # Save config
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / 'training_config.json', 'w') as f:
        json.dump(train_config, f, indent=2, default=str)
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create datasets
    print("\nLoading datasets...")
    train_dataset = CancerEmbeddingDataset(
        embeddings_dir=train_embeddings_dir,
        use_cls=use_cls,
        use_mean=use_mean,
        max_windows=max_windows
    )
    
    val_dataset = CancerEmbeddingDataset(
        embeddings_dir=val_embeddings_dir,
        use_cls=use_cls,
        use_mean=use_mean,
        max_windows=max_windows
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True if device == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True if device == 'cuda' else False
    )
    
    # Create model
    print("\nCreating model...")
    model = create_model(train_config)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Aggregation method: {aggregation}")
    print(f"Hidden layers: {hidden_dims}")
    print(f"Using CLS embeddings: {use_cls}")
    print(f"Using mean embeddings: {use_mean}")
    
    # Create trainer
    trainer = Trainer(model, train_loader, val_loader, train_config, device)
    
    # Train
    trainer.train()


if __name__ == "__main__":
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)