
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, precision_recall_curve,
    average_precision_score, matthews_corrcoef, cohen_kappa_score,
    balanced_accuracy_score, log_loss, brier_score_loss,
    classification_report, roc_auc_score, top_k_accuracy_score
)
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


def load_data(filepath):
    """Load the classification results CSV"""
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} samples")
    print(f"Columns: {df.columns.tolist()}")
    return df


def calculate_metrics(y_true, y_pred, y_prob_matrix, num_classes=33):
    """Calculate all classification metrics for multi-class problem"""
    metrics = {}
    
    # Basic metrics - macro and weighted averages
    metrics['Accuracy'] = accuracy_score(y_true, y_pred)
    metrics['Balanced Accuracy'] = balanced_accuracy_score(y_true, y_pred)
    
    # Precision, Recall, F1 - different averaging methods
    metrics['Precision (Macro)'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['Precision (Weighted)'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    metrics['Recall (Macro)'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['Recall (Weighted)'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    metrics['F1-Score (Macro)'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['F1-Score (Weighted)'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # Advanced metrics
    metrics['Matthews Correlation Coefficient'] = matthews_corrcoef(y_true, y_pred)
    metrics['Cohens Kappa'] = cohen_kappa_score(y_true, y_pred)
    
    # Top-k accuracy
    if y_prob_matrix.shape[1] >= 3:
        metrics['Top-3 Accuracy'] = top_k_accuracy_score(y_true, y_prob_matrix, k=3)
    if y_prob_matrix.shape[1] >= 5:
        metrics['Top-5 Accuracy'] = top_k_accuracy_score(y_true, y_prob_matrix, k=5)
    
    # Probability-based metrics
    try:
        # ROC AUC for multi-class (one-vs-rest)
        y_true_bin = label_binarize(y_true, classes=range(num_classes))
        metrics['AUC-ROC (Macro)'] = roc_auc_score(y_true_bin, y_prob_matrix, average='macro', multi_class='ovr')
        metrics['AUC-ROC (Weighted)'] = roc_auc_score(y_true_bin, y_prob_matrix, average='weighted', multi_class='ovr')
    except:
        pass
    
    metrics['Log Loss'] = log_loss(y_true, y_prob_matrix)
    
    return metrics


def print_metrics(metrics):
    """Print metrics in a formatted table"""
    print("\n" + "="*60)
    print("MULTI-CLASS CLASSIFICATION METRICS")
    print("="*60)
    
    print("\nOverall Performance Metrics:")
    print(f"  Accuracy:          {metrics['Accuracy']:.4f}")
    print(f"  Balanced Accuracy: {metrics['Balanced Accuracy']:.4f}")
    if 'Top-3 Accuracy' in metrics:
        print(f"  Top-3 Accuracy:    {metrics['Top-3 Accuracy']:.4f}")
    if 'Top-5 Accuracy' in metrics:
        print(f"  Top-5 Accuracy:    {metrics['Top-5 Accuracy']:.4f}")
    
    print("\nMacro-Averaged Metrics (equal weight per class):")
    print(f"  Precision:         {metrics['Precision (Macro)']:.4f}")
    print(f"  Recall:            {metrics['Recall (Macro)']:.4f}")
    print(f"  F1-Score:          {metrics['F1-Score (Macro)']:.4f}")
    if 'AUC-ROC (Macro)' in metrics:
        print(f"  AUC-ROC:           {metrics['AUC-ROC (Macro)']:.4f}")
    
    print("\nWeighted-Averaged Metrics (weighted by class support):")
    print(f"  Precision:         {metrics['Precision (Weighted)']:.4f}")
    print(f"  Recall:            {metrics['Recall (Weighted)']:.4f}")
    print(f"  F1-Score:          {metrics['F1-Score (Weighted)']:.4f}")
    if 'AUC-ROC (Weighted)' in metrics:
        print(f"  AUC-ROC:           {metrics['AUC-ROC (Weighted)']:.4f}")
    
    print("\nAdvanced Metrics:")
    print(f"  MCC:               {metrics['Matthews Correlation Coefficient']:.4f}")
    print(f"  Cohen's Kappa:     {metrics['Cohens Kappa']:.4f}")
    
    print("\nProbability-Based Metrics:")
    print(f"  Log Loss:          {metrics['Log Loss']:.4f}")
    print("="*60 + "\n")


def plot_confusion_matrix(y_true, y_pred, num_classes=33, save_path='confusion_matrix.png'):
    """Plot confusion matrix heatmap for multi-class"""
    cm = confusion_matrix(y_true, y_pred)
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 9))
    
    # Raw counts
    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues', cbar=True, ax=ax1,
                xticklabels=range(num_classes), yticklabels=range(num_classes))
    ax1.set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('True Label', fontsize=12)
    ax1.set_xlabel('Predicted Label', fontsize=12)
    
    # Normalized
    sns.heatmap(cm_normalized, annot=False, fmt='.2f', cmap='Blues', cbar=True, ax=ax2,
                xticklabels=range(num_classes), yticklabels=range(num_classes))
    ax2.set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('True Label', fontsize=12)
    ax2.set_xlabel('Predicted Label', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_per_class_metrics(y_true, y_pred, num_classes=33, save_path='per_class_metrics.png'):
    """Plot precision, recall, and F1-score for each class"""
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    
    classes = [str(i) for i in range(num_classes)]
    precisions = [report[str(i)]['precision'] for i in range(num_classes)]
    recalls = [report[str(i)]['recall'] for i in range(num_classes)]
    f1_scores = [report[str(i)]['f1-score'] for i in range(num_classes)]
    supports = [report[str(i)]['support'] for i in range(num_classes)]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Precision
    axes[0, 0].bar(range(num_classes), precisions, color='skyblue', edgecolor='black')
    axes[0, 0].set_xlabel('Class', fontsize=11)
    axes[0, 0].set_ylabel('Precision', fontsize=11)
    axes[0, 0].set_title('Precision by Class', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylim([0, 1.05])
    axes[0, 0].grid(axis='y', alpha=0.3)
    axes[0, 0].set_xticks(range(num_classes))
    
    # Recall
    axes[0, 1].bar(range(num_classes), recalls, color='lightcoral', edgecolor='black')
    axes[0, 1].set_xlabel('Class', fontsize=11)
    axes[0, 1].set_ylabel('Recall', fontsize=11)
    axes[0, 1].set_title('Recall by Class', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylim([0, 1.05])
    axes[0, 1].grid(axis='y', alpha=0.3)
    axes[0, 1].set_xticks(range(num_classes))
    
    # F1-Score
    axes[1, 0].bar(range(num_classes), f1_scores, color='lightgreen', edgecolor='black')
    axes[1, 0].set_xlabel('Class', fontsize=11)
    axes[1, 0].set_ylabel('F1-Score', fontsize=11)
    axes[1, 0].set_title('F1-Score by Class', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylim([0, 1.05])
    axes[1, 0].grid(axis='y', alpha=0.3)
    axes[1, 0].set_xticks(range(num_classes))
    
    # Support
    axes[1, 1].bar(range(num_classes), supports, color='plum', edgecolor='black')
    axes[1, 1].set_xlabel('Class', fontsize=11)
    axes[1, 1].set_ylabel('Support (Sample Count)', fontsize=11)
    axes[1, 1].set_title('Class Distribution in Test Set', fontsize=12, fontweight='bold')
    axes[1, 1].grid(axis='y', alpha=0.3)
    axes[1, 1].set_xticks(range(num_classes))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_roc_curves_multiclass(y_true, y_prob_matrix, num_classes=33, save_path='roc_curves_multiclass.png'):
    """Plot ROC curves for multi-class (one-vs-rest) - showing macro average"""
    y_true_bin = label_binarize(y_true, classes=range(num_classes))
    
    # Compute ROC curve and AUC for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(num_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_prob_matrix[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    # Compute macro-average ROC curve
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(num_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(num_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= num_classes
    
    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])
    
    # Plot
    plt.figure(figsize=(10, 8))
    
    # Plot some individual class curves (first 5 classes as examples)
    colors = plt.cm.Set3(np.linspace(0, 1, min(5, num_classes)))
    for i, color in zip(range(min(5, num_classes)), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=1.5, alpha=0.7,
                 label=f'Class {i} (AUC = {roc_auc[i]:.3f})')
    
    # Plot macro-average
    plt.plot(fpr["macro"], tpr["macro"], color='navy', lw=3,
             label=f'Macro-average (AUC = {roc_auc["macro"]:.3f})')
    
    # Plot random classifier
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves (One-vs-Rest)\nShowing Macro-Average and First 5 Classes', 
              fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_prediction_confidence(y_true, y_pred, y_prob_matrix, save_path='prediction_confidence.png'):
    """Plot distribution of prediction confidence (max probability)"""
    max_probs = np.max(y_prob_matrix, axis=1)
    correct = (y_true == y_pred)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Histogram of max probabilities
    axes[0].hist(max_probs[correct], bins=50, alpha=0.6, color='green', 
                 label=f'Correct ({correct.sum()})', edgecolor='black', density=True)
    axes[0].hist(max_probs[~correct], bins=50, alpha=0.6, color='red', 
                 label=f'Incorrect ({(~correct).sum()})', edgecolor='black', density=True)
    axes[0].set_xlabel('Maximum Predicted Probability', fontsize=11)
    axes[0].set_ylabel('Density', fontsize=11)
    axes[0].set_title('Prediction Confidence Distribution', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Accuracy vs confidence bins
    bins = np.linspace(0, 1, 21)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    accuracies = []
    counts = []
    
    for i in range(len(bins)-1):
        mask = (max_probs >= bins[i]) & (max_probs < bins[i+1])
        if mask.sum() > 0:
            accuracies.append((y_true[mask] == y_pred[mask]).mean())
            counts.append(mask.sum())
        else:
            accuracies.append(0)
            counts.append(0)
    
    axes[1].plot(bin_centers, accuracies, 'o-', linewidth=2, markersize=8, label='Actual Accuracy')
    axes[1].plot([0, 1], [0, 1], '--', color='gray', linewidth=2, label='Perfect Calibration')
    axes[1].set_xlabel('Confidence Bin (Max Probability)', fontsize=11)
    axes[1].set_ylabel('Accuracy', fontsize=11)
    axes[1].set_title('Accuracy vs Confidence', fontsize=12, fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[1].set_xlim([0, 1])
    axes[1].set_ylim([0, 1.05])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_class_prediction_distribution(y_true, y_pred, num_classes=33, save_path='class_prediction_distribution.png'):
    """Plot how often each class is predicted"""
    true_counts = pd.Series(y_true).value_counts().sort_index()
    pred_counts = pd.Series(y_pred).value_counts().sort_index()
    
    # Ensure all classes are represented
    for i in range(num_classes):
        if i not in true_counts.index:
            true_counts[i] = 0
        if i not in pred_counts.index:
            pred_counts[i] = 0
    
    true_counts = true_counts.sort_index()
    pred_counts = pred_counts.sort_index()
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    x = np.arange(num_classes)
    width = 0.35
    
    # Side-by-side comparison
    axes[0].bar(x - width/2, true_counts.values, width, label='True Labels', 
                color='skyblue', edgecolor='black')
    axes[0].bar(x + width/2, pred_counts.values, width, label='Predicted Labels', 
                color='lightcoral', edgecolor='black')
    axes[0].set_xlabel('Class', fontsize=11)
    axes[0].set_ylabel('Count', fontsize=11)
    axes[0].set_title('True vs Predicted Class Distribution', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].set_xticks(x)
    axes[0].grid(axis='y', alpha=0.3)
    
    # Difference plot
    difference = pred_counts.values - true_counts.values
    colors = ['green' if d >= 0 else 'red' for d in difference]
    axes[1].bar(x, difference, color=colors, edgecolor='black', alpha=0.7)
    axes[1].axhline(y=0, color='black', linestyle='-', linewidth=1)
    axes[1].set_xlabel('Class', fontsize=11)
    axes[1].set_ylabel('Difference (Predicted - True)', fontsize=11)
    axes[1].set_title('Prediction Bias by Class', fontsize=12, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_topk_analysis(y_true, y_prob_matrix, save_path='topk_analysis.png'):
    """Analyze top-k predictions"""
    num_samples = len(y_true)
    k_values = [1, 3, 5, 10]
    accuracies = []
    
    for k in k_values:
        if k <= y_prob_matrix.shape[1]:
            top_k_preds = np.argsort(y_prob_matrix, axis=1)[:, -k:]
            correct = np.array([y_true[i] in top_k_preds[i] for i in range(num_samples)])
            accuracies.append(correct.mean())
        else:
            accuracies.append(None)
    
    # Filter out None values
    valid_k = [k for k, acc in zip(k_values, accuracies) if acc is not None]
    valid_acc = [acc for acc in accuracies if acc is not None]
    
    plt.figure(figsize=(10, 6))
    plt.plot(valid_k, valid_acc, 'o-', linewidth=2, markersize=10, color='darkblue')
    plt.xlabel('k (Top-k Predictions)', fontsize=12)
    plt.ylabel('Top-k Accuracy', fontsize=12)
    plt.title('Top-k Accuracy Analysis', fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.ylim([0, 1.05])
    
    # Add value labels
    for k, acc in zip(valid_k, valid_acc):
        plt.text(k, acc + 0.02, f'{acc:.3f}', ha='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_class_distribution(y_true, num_classes=33, save_path='class_distribution.png'):
    """Plot class distribution"""
    class_counts = pd.Series(y_true).value_counts().sort_index()
    
    # Ensure all classes are represented
    for i in range(num_classes):
        if i not in class_counts.index:
            class_counts[i] = 0
    class_counts = class_counts.sort_index()
    
    plt.figure(figsize=(14, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, num_classes))
    bars = plt.bar(range(num_classes), class_counts.values, 
                   color=colors, edgecolor='black', linewidth=0.5)
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.title('Class Distribution in Dataset', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    plt.xticks(range(num_classes))
    
    # Add horizontal line for mean
    mean_count = class_counts.mean()
    plt.axhline(y=mean_count, color='red', linestyle='--', linewidth=2, 
                label=f'Mean = {mean_count:.1f}')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_misclassification_matrix(y_true, y_pred, num_classes=33, save_path='misclassification_matrix.png'):
    """Plot which classes are confused with which"""
    cm = confusion_matrix(y_true, y_pred)
    
    # Create misclassification matrix (off-diagonal elements)
    misclass = cm.copy()
    np.fill_diagonal(misclass, 0)
    
    plt.figure(figsize=(14, 12))
    sns.heatmap(misclass, annot=False, cmap='Reds', cbar=True,
                xticklabels=range(num_classes), yticklabels=range(num_classes))
    plt.title('Misclassification Matrix\n(showing only incorrect predictions)', 
              fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_most_confused_pairs(y_true, y_pred, num_classes=33, top_n=10, save_path='most_confused_pairs.png'):
    """Plot the most commonly confused class pairs"""
    cm = confusion_matrix(y_true, y_pred)
    
    # Get all misclassification pairs
    confusion_pairs = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and cm[i, j] > 0:
                confusion_pairs.append((i, j, cm[i, j]))
    
    # Sort by count
    confusion_pairs.sort(key=lambda x: x[2], reverse=True)
    top_pairs = confusion_pairs[:top_n]
    
    if len(top_pairs) == 0:
        print("No misclassifications found!")
        return
    
    labels = [f"{true}→{pred}" for true, pred, _ in top_pairs]
    counts = [count for _, _, count in top_pairs]
    
    plt.figure(figsize=(12, 8))
    bars = plt.barh(labels, counts, color='salmon', edgecolor='black')
    plt.xlabel('Number of Misclassifications', fontsize=12)
    plt.ylabel('True → Predicted', fontsize=12)
    plt.title(f'Top {top_n} Most Confused Class Pairs', fontsize=14, fontweight='bold')
    plt.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (bar, count) in enumerate(zip(bars, counts)):
        plt.text(count + max(counts)*0.01, i, str(count), 
                va='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def create_metrics_table(metrics, save_path='metrics_table.csv'):
    """Save metrics to a CSV file"""
    metrics_df = pd.DataFrame(list(metrics.items()), columns=['Metric', 'Value'])
    metrics_df.to_csv(save_path, index=False)
    print(f"Saved: {save_path}")


def create_classification_report_table(y_true, y_pred, num_classes=33, save_path='classification_report.csv'):
    """Create and save detailed classification report"""
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    
    # Extract per-class metrics
    data = []
    for i in range(num_classes):
        class_key = str(i)
        if class_key in report:
            data.append({
                'Class': i,
                'Precision': report[class_key]['precision'],
                'Recall': report[class_key]['recall'],
                'F1-Score': report[class_key]['f1-score'],
                'Support': int(report[class_key]['support'])
            })
    
    df = pd.DataFrame(data)
    df.to_csv(save_path, index=False)
    print(f"Saved: {save_path}")
    return df


def main(csv_filepath, output_dir, num_classes=33):
    """
    Main function to run complete multi-class classification analysis
    
    Parameters:
    -----------
    csv_filepath : str
        Path to CSV file with columns: sample_id, true_label, predicted_label, 
        correct, prob_class_0, prob_class_1, ..., prob_class_N
    output_dir : str
        Directory to save all outputs
    num_classes : int
        Number of classes in the classification problem
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*60)
    print("MULTI-CLASS CLASSIFICATION ANALYSIS")
    print("="*60)
    print(f"Number of classes: {num_classes}")
    print(f"Output directory: {output_dir}\n")
    
    # Load data
    print("Loading data...")
    df = load_data(csv_filepath)
    
    # Extract labels and predictions
    y_true = df['true_label'].values
    y_pred = df['predicted_label'].values
    
    # Extract probability matrix
    prob_columns = [col for col in df.columns if col.startswith('prob_class_')]
    y_prob_matrix = df[prob_columns].values
    
    print(f"Data shape: {df.shape}")
    print(f"Probability matrix shape: {y_prob_matrix.shape}")
    print()
    
    # Calculate metrics
    print("Calculating metrics...")
    metrics = calculate_metrics(y_true, y_pred, y_prob_matrix, num_classes)
    print_metrics(metrics)
    
    # Save metrics table
    create_metrics_table(metrics, os.path.join(output_dir, 'metrics_summary.csv'))
    
    # Create classification report
    create_classification_report_table(y_true, y_pred, num_classes, 
                                      os.path.join(output_dir, 'per_class_metrics.csv'))
    
    # Generate plots
    print("\nGenerating visualizations...")
    print("-" * 60)
    
    plot_confusion_matrix(y_true, y_pred, num_classes, 
                         os.path.join(output_dir, 'confusion_matrix.png'))
    
    plot_per_class_metrics(y_true, y_pred, num_classes,
                          os.path.join(output_dir, 'per_class_performance.png'))
    
    plot_roc_curves_multiclass(y_true, y_prob_matrix, num_classes,
                               os.path.join(output_dir, 'roc_curves.png'))
    
    plot_prediction_confidence(y_true, y_pred, y_prob_matrix,
                               os.path.join(output_dir, 'prediction_confidence.png'))
    
    plot_class_prediction_distribution(y_true, y_pred, num_classes,
                                       os.path.join(output_dir, 'prediction_distribution.png'))
    
    plot_topk_analysis(y_true, y_prob_matrix,
                      os.path.join(output_dir, 'topk_accuracy.png'))
    
    plot_class_distribution(y_true, num_classes,
                           os.path.join(output_dir, 'class_distribution.png'))
    
    plot_misclassification_matrix(y_true, y_pred, num_classes,
                                  os.path.join(output_dir, 'misclassification_matrix.png'))
    
    plot_most_confused_pairs(y_true, y_pred, num_classes,
                            os.path.join(output_dir, 'most_confused_pairs.png'))
    
    print("-" * 60)
    print(f"\n✓ Analysis complete! All outputs saved to: {output_dir}")
    print("="*60)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python classification_analysis.py <path_to_csv> <output_dir> [num_classes]")
        print("\nExample:")
        print("  python classification_analysis.py results.csv /data/outputs 33")
        sys.exit(1)
    
    csv_path = sys.argv[1]
    output_dir = sys.argv[2]
    num_classes = int(sys.argv[3]) if len(sys.argv) > 3 else 33
    
    main(csv_path, output_dir, num_classes)