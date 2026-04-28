import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[3]))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import json
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from models.cancer_type_classifier import CancerTypeClassifier, create_model
from train.dataset import CancerEmbeddingDataset, collate_fn
from config.load_config import load_config_cancer_type


class CancerTypePredictor:
    def __init__(self, checkpoint_path, device='cuda'):
        """
        Args:
            checkpoint_path: Path to trained model checkpoint (.pt file)
            device: 'cuda' or 'cpu'
        """
        self.device = device
        self.checkpoint_path = Path(checkpoint_path)
        
        # Load checkpoint
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        
        self.config = checkpoint['config']
        self.epoch = checkpoint['epoch']
        self.metrics = checkpoint.get('metrics', {})
        
        # Create and load model
        self.model = create_model(self.config)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        
        print(f"Model loaded successfully (trained for {self.epoch + 1} epochs)")
        print(f"Model metrics: {self.metrics}")
    
    @torch.no_grad()
    def predict_batch(self, batch, return_probabilities=False):
        """
        Predict on a batch of samples
        
        Args:
            batch: Dictionary containing 'cls' and/or 'mean' embeddings
            return_probabilities: If True, return softmax probabilities
        
        Returns:
            predictions: Predicted class indices
            probabilities: Class probabilities (if return_probabilities=True)
        """
        # Move to device - ONLY the embeddings the model was trained with
        cls_emb = None
        mean_emb = None
        
        if self.config.get('use_cls', True):
            cls_emb = batch.get('cls', None)
            if cls_emb is not None:
                cls_emb = cls_emb.to(self.device)
        
        if self.config.get('use_mean', True):
            mean_emb = batch.get('mean', None)
            if mean_emb is not None:
                mean_emb = mean_emb.to(self.device)
        
        # Forward pass
        logits = self.model(cls_emb, mean_emb)
        
        # Get predictions
        predictions = logits.argmax(dim=1).cpu().numpy()
        
        if return_probabilities:
            probabilities = F.softmax(logits, dim=1).cpu().numpy()
            return predictions, probabilities
        
        return predictions
    @torch.no_grad()
    def predict_dataset(self, dataset, batch_size=32, num_workers=4, return_probabilities=False):
        """
        Predict on entire dataset
        
        Args:
            dataset: CancerEmbeddingDataset
            batch_size: Batch size for inference
            num_workers: Number of dataloader workers
            return_probabilities: If True, return probabilities
        
        Returns:
            results: Dictionary with predictions, labels, sample_ids, and optionally probabilities
        """
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=True if self.device == 'cuda' else False
        )
        
        all_predictions = []
        all_probabilities = [] if return_probabilities else None
        all_labels = []
        all_sample_ids = []
        
        for batch in tqdm(dataloader, desc="Predicting"):
            if return_probabilities:
                preds, probs = self.predict_batch(batch, return_probabilities=True)
                all_probabilities.extend(probs)
            else:
                preds = self.predict_batch(batch, return_probabilities=False)
            
            all_predictions.extend(preds)
            all_labels.extend(batch['labels'].numpy())
            all_sample_ids.extend(batch['sample_ids'])
        
        results = {
            'predictions': np.array(all_predictions),
            'labels': np.array(all_labels),
            'sample_ids': all_sample_ids
        }
        
        if return_probabilities:
            results['probabilities'] = np.array(all_probabilities)
        
        return results
    
    @torch.no_grad()
    def predict_single(self, embedding_file, return_probabilities=False):
        """
        Predict on a single sample
        
        Args:
            embedding_file: Path to .pt file containing embeddings
            return_probabilities: If True, return probabilities
        
        Returns:
            prediction: Predicted class index
            probability: Class probabilities (if return_probabilities=True)
        """
        # Load embeddings
        data = torch.load(embedding_file)
        
        # Prepare batch - ONLY what the model expects
        cls_emb = None
        mean_emb = None
        
        if self.config.get('use_cls', True):
            if 'cls' in data:
                cls_emb = data['cls'].unsqueeze(0).to(self.device)  # Add batch dimension
        
        if self.config.get('use_mean', True):
            if 'mean' in data:
                mean_emb = data['mean'].unsqueeze(0).to(self.device)
        
        # Forward pass
        logits = self.model(cls_emb, mean_emb)
        
        # Get prediction
        prediction = logits.argmax(dim=1).item()
        
        if return_probabilities:
            probabilities = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            return prediction, probabilities
        
        return prediction
    def evaluate(self, dataset, batch_size=32, num_workers=4, output_dir=None):
        """
        Evaluate model on dataset and optionally save results
        
        Args:
            dataset: CancerEmbeddingDataset
            batch_size: Batch size for inference
            num_workers: Number of dataloader workers
            output_dir: Directory to save evaluation results (optional)
        
        Returns:
            metrics: Dictionary with evaluation metrics
        """
        print("\nEvaluating model...")
        
        # Get predictions
        results = self.predict_dataset(
            dataset, 
            batch_size=batch_size, 
            num_workers=num_workers,
            return_probabilities=True
        )
        
        predictions = results['predictions']
        labels = results['labels']
        probabilities = results['probabilities']
        sample_ids = results['sample_ids']
        
        # Calculate metrics
        accuracy = accuracy_score(labels, predictions)
        f1_weighted = f1_score(labels, predictions, average='weighted')
        f1_macro = f1_score(labels, predictions, average='macro')
        
        # Classification report
        report = classification_report(labels, predictions, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(labels, predictions)
        
        metrics = {
            'accuracy': accuracy,
            'f1_weighted': f1_weighted,
            'f1_macro': f1_macro,
            'classification_report': report,
            'confusion_matrix': cm.tolist()
        }
        
        print(f"\nEvaluation Results:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  F1 Score (Weighted): {f1_weighted:.4f}")
        print(f"  F1 Score (Macro): {f1_macro:.4f}")
        
        # Save results if output_dir specified
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Save metrics
            with open(output_path / 'evaluation_metrics.json', 'w') as f:
                json.dump(metrics, f, indent=2)
            
            # Save predictions
            predictions_df = pd.DataFrame({
                'sample_id': sample_ids,
                'true_label': labels,
                'predicted_label': predictions,
                'correct': labels == predictions
            })
            
            # Add probability columns
            for i in range(probabilities.shape[1]):
                predictions_df[f'prob_class_{i}'] = probabilities[:, i]
            
            predictions_df.to_csv(output_path / 'predictions.csv', index=False)
            
            # Plot confusion matrix
            self._plot_confusion_matrix(cm, output_path)
            
            # Plot per-class metrics
            self._plot_per_class_metrics(report, output_path)
            
            print(f"\n✓ Results saved to {output_path}")
        
        return metrics
    
    def _plot_confusion_matrix(self, cm, output_dir):
        """Plot and save confusion matrix"""
        plt.figure(figsize=(14, 12))
        sns.heatmap(
            cm, 
            annot=False, 
            fmt='d', 
            cmap='Blues', 
            cbar=True,
            square=True
        )
        plt.title('Confusion Matrix', fontsize=16)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.savefig(output_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Normalized confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        plt.figure(figsize=(14, 12))
        sns.heatmap(
            cm_normalized, 
            annot=False, 
            fmt='.2f', 
            cmap='Blues', 
            cbar=True,
            square=True,
            vmin=0,
            vmax=1
        )
        plt.title('Normalized Confusion Matrix', fontsize=16)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.savefig(output_dir / 'confusion_matrix_normalized.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_per_class_metrics(self, report, output_dir):
        """Plot per-class precision, recall, and F1 scores"""
        # Extract per-class metrics
        classes = []
        precisions = []
        recalls = []
        f1_scores = []
        
        for key, value in report.items():
            if key.isdigit():
                classes.append(int(key))
                precisions.append(value['precision'])
                recalls.append(value['recall'])
                f1_scores.append(value['f1-score'])
        
        # Sort by class number
        sorted_indices = np.argsort(classes)
        classes = [classes[i] for i in sorted_indices]
        precisions = [precisions[i] for i in sorted_indices]
        recalls = [recalls[i] for i in sorted_indices]
        f1_scores = [f1_scores[i] for i in sorted_indices]
        
        # Plot
        fig, axes = plt.subplots(3, 1, figsize=(14, 12))
        
        axes[0].bar(classes, precisions, color='steelblue', alpha=0.8)
        axes[0].set_ylabel('Precision', fontsize=12)
        axes[0].set_title('Per-Class Precision', fontsize=14)
        axes[0].grid(axis='y', alpha=0.3)
        axes[0].set_ylim([0, 1])
        
        axes[1].bar(classes, recalls, color='coral', alpha=0.8)
        axes[1].set_ylabel('Recall', fontsize=12)
        axes[1].set_title('Per-Class Recall', fontsize=14)
        axes[1].grid(axis='y', alpha=0.3)
        axes[1].set_ylim([0, 1])
        
        axes[2].bar(classes, f1_scores, color='mediumseagreen', alpha=0.8)
        axes[2].set_xlabel('Class', fontsize=12)
        axes[2].set_ylabel('F1 Score', fontsize=12)
        axes[2].set_title('Per-Class F1 Score', fontsize=14)
        axes[2].grid(axis='y', alpha=0.3)
        axes[2].set_ylim([0, 1])
        
        plt.tight_layout()
        plt.savefig(output_dir / 'per_class_metrics.png', dpi=300, bbox_inches='tight')
        plt.close()


def main(args=None):
    # Load config
    if args:
        config = load_config_cancer_type(args)
    else:
        config = load_config_cancer_type()
    
    # === Paths ===
    checkpoint_path = config['prediction']['checkpoint_path']  # Can be 'best_checkpoint.pt' or 'last_checkpoint.pt'
    test_embeddings_dir = config['paths']['embeddings']['test']
    output_dir = config['prediction']['output_dir']
    
    # === Prediction parameters ===
    batch_size = config['prediction'].get('batch_size', 32)
    num_workers = config['prediction'].get('num_workers', 4)
    use_cls = config['classifier'].get('use_cls', True)
    use_mean = config['classifier'].get('use_mean', True)
    max_windows = config['classifier'].get('max_windows', 40)
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create predictor
    predictor = CancerTypePredictor(checkpoint_path, device=device)
    
    # Load test dataset
    print(f"\nLoading test dataset from {test_embeddings_dir}...")
    test_dataset = CancerEmbeddingDataset(
        embeddings_dir=test_embeddings_dir,
        use_cls=use_cls,
        use_mean=use_mean,
        max_windows=max_windows
    )
    
    # Evaluate
    metrics = predictor.evaluate(
        test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        output_dir=output_dir
    )
    
    # Example: Predict on single sample
    print("\n" + "="*80)
    print("Example: Single sample prediction")
    print("="*80)
    
    sample_files = list(Path(test_embeddings_dir).glob("*.pt"))
    if sample_files:
        sample_file = sample_files[0]
        prediction, probabilities = predictor.predict_single(sample_file, return_probabilities=True)
        
        print(f"\nSample: {sample_file.name}")
        print(f"Predicted class: {prediction}")
        print(f"Top 5 predicted probabilities:")
        top5_indices = np.argsort(probabilities)[-5:][::-1]
        for idx in top5_indices:
            print(f"  Class {idx}: {probabilities[idx]:.4f}")
    
    print("\n" + "="*80)
    print("Prediction completed!")
    print("="*80)


def predict_single_sample(checkpoint_path, embedding_file, device='cuda'):
    """
    Standalone function to predict on a single sample
    
    Args:
        checkpoint_path: Path to model checkpoint
        embedding_file: Path to .pt embedding file
        device: 'cuda' or 'cpu'
    
    Returns:
        prediction: Predicted class
        probabilities: Class probabilities
    """
    predictor = CancerTypePredictor(checkpoint_path, device=device)
    prediction, probabilities = predictor.predict_single(embedding_file, return_probabilities=True)
    
    return prediction, probabilities


if __name__ == "__main__":
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)