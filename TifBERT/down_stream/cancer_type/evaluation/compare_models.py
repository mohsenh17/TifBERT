"""
Multi-Model Comparison Script for Multi-Class Classification
Compares multiple models side-by-side with comparative metrics and visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, 
    matthews_corrcoef, cohen_kappa_score,
    balanced_accuracy_score, log_loss,
    classification_report, roc_auc_score, top_k_accuracy_score
)
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10


def load_model_data(filepath, sep='\t'):
    """Load a single model's results from TSV/CSV file"""
    df = pd.read_csv(filepath, sep=sep)
    print(f"  Loaded: {filepath} ({len(df)} samples)")
    return df


def extract_predictions(df):
    """Extract labels and probability matrix from dataframe"""
    y_true = df['true_label'].values
    y_pred = df['predicted_label'].values
    
    # Extract probability matrix
    prob_columns = [col for col in df.columns if col.startswith('prob_class_')]
    y_prob_matrix = df[prob_columns].values
    
    return y_true, y_pred, y_prob_matrix


def calculate_all_metrics(y_true, y_pred, y_prob_matrix, num_classes=33):
    """Calculate comprehensive metrics for a single model"""
    metrics = {}
    
    # Basic metrics
    metrics['Accuracy'] = accuracy_score(y_true, y_pred)
    metrics['Balanced Accuracy'] = balanced_accuracy_score(y_true, y_pred)
    
    # Averaged metrics
    metrics['Precision (Macro)'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['Precision (Weighted)'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    metrics['Recall (Macro)'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['Recall (Weighted)'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    metrics['F1-Score (Macro)'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['F1-Score (Weighted)'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # Advanced metrics
    metrics['MCC'] = matthews_corrcoef(y_true, y_pred)
    metrics['Cohens Kappa'] = cohen_kappa_score(y_true, y_pred)
    
    # Top-k accuracy
    if y_prob_matrix.shape[1] >= 3:
        metrics['Top-3 Accuracy'] = top_k_accuracy_score(y_true, y_prob_matrix, k=3)
    if y_prob_matrix.shape[1] >= 5:
        metrics['Top-5 Accuracy'] = top_k_accuracy_score(y_true, y_prob_matrix, k=5)
    
    # Probability-based metrics
    try:
        y_true_bin = label_binarize(y_true, classes=range(num_classes))
        metrics['AUC-ROC (Macro)'] = roc_auc_score(y_true_bin, y_prob_matrix, average='macro', multi_class='ovr')
        metrics['AUC-ROC (Weighted)'] = roc_auc_score(y_true_bin, y_prob_matrix, average='weighted', multi_class='ovr')
    except:
        pass
    
    metrics['Log Loss'] = log_loss(y_true, y_prob_matrix)
    
    return metrics


def create_comparison_table(all_metrics, model_names, save_path='model_comparison.csv'):
    """Create a comparison table of all models"""
    comparison_df = pd.DataFrame(all_metrics).T
    #comparison_df.columns = model_names
    comparison_df = comparison_df.round(4)
    
    # Add a "Best Model" column
    comparison_df['Best Model'] = comparison_df.idxmax(axis=1)
    
    # For metrics where lower is better
    lower_is_better = ['Log Loss']
    for metric in lower_is_better:
        if metric in comparison_df.index:
            comparison_df.loc[metric, 'Best Model'] = comparison_df.loc[metric, model_names].idxmin()
    
    comparison_df.to_csv(save_path)
    print(f"Saved: {save_path}")
    return comparison_df


def plot_metric_comparison(all_metrics, model_names, save_path='metrics_comparison.pdf'):
    """Plot comparison of key metrics across models"""
    key_metrics = [
        'Accuracy', 'Balanced Accuracy', 'F1-Score (Macro)', 
        'F1-Score (Weighted)', 'Top-3 Accuracy', 'Cohens Kappa'
    ]
    
    # Filter to only available metrics
    key_metrics = [m for m in key_metrics if m in all_metrics]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(model_names)))
    
    for idx, metric in enumerate(key_metrics):
        if idx < len(axes):
            values = [all_metrics[metric][model] for model in model_names]
            bars = axes[idx].bar(range(len(model_names)), values, color=colors, edgecolor='black')
            axes[idx].set_xticks(range(len(model_names)))
            axes[idx].set_xticklabels(model_names, rotation=45, ha='right')
            axes[idx].set_ylabel('Score', fontsize=11)
            axes[idx].set_title(metric, fontsize=12, fontweight='bold')
            axes[idx].grid(axis='y', alpha=0.3)
            axes[idx].set_ylim([0, 1.05])
            
            # Highlight best model
            best_idx = values.index(max(values))
            bars[best_idx].set_edgecolor('red')
            bars[best_idx].set_linewidth(3)
            
            # Add value labels
            for i, (bar, val) in enumerate(zip(bars, values)):
                axes[idx].text(bar.get_x() + bar.get_width()/2., val + 0.02,
                             f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Hide unused subplots
    for idx in range(len(key_metrics), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_confusion_matrices_comparison(all_y_true, all_y_pred, model_names, num_classes=33, 
                                       save_path='confusion_matrices_comparison.pdf'):
    """Plot confusion matrices for all models in a grid"""
    n_models = len(model_names)
    cols = 3
    rows = (n_models + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(18, 6*rows))
    axes = axes.flatten() if n_models > 1 else [axes]
    
    for idx, (model_name, y_true, y_pred) in enumerate(zip(model_names, all_y_true, all_y_pred)):
        cm = confusion_matrix(y_true, y_pred)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(cm_normalized, annot=False, cmap='Blues', cbar=True, ax=axes[idx],
                    xticklabels=range(0, num_classes, 5), yticklabels=range(0, num_classes, 5))
        axes[idx].set_title(f'{model_name}\nAccuracy: {accuracy_score(y_true, y_pred):.3f}', 
                           fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('True Label', fontsize=10)
        axes[idx].set_xlabel('Predicted Label', fontsize=10)
    
    # Hide unused subplots
    for idx in range(n_models, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_per_class_f1_comparison(all_y_true, all_y_pred, model_names, num_classes=33,
                                 save_path='per_class_f1_comparison.pdf'):
    """Compare F1-scores per class across all models"""
    fig, ax = plt.subplots(figsize=(16, 8))
    
    x = np.arange(num_classes)
    width = 0.8 / len(model_names)
    colors = plt.cm.Set3(np.linspace(0, 1, len(model_names)))
    
    for idx, (model_name, y_true, y_pred, color) in enumerate(zip(model_names, all_y_true, all_y_pred, colors)):
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        f1_scores = [report[str(i)]['f1-score'] if str(i) in report else 0 for i in range(num_classes)]
        
        offset = (idx - len(model_names)/2 + 0.5) * width
        ax.bar(x + offset, f1_scores, width, label=model_name, color=color, edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('F1-Score', fontsize=12)
    ax.set_title('Per-Class F1-Score Comparison Across Models', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_ylim([0, 1.05])
    ax.legend(loc='upper right', ncol=2)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_roc_comparison(all_y_true, all_y_prob, model_names, num_classes=33,
                       save_path='roc_comparison.pdf'):
    """Plot ROC curves for all models on the same plot (macro-average)"""
    plt.figure(figsize=(10, 8))
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(model_names)))
    
    for y_true, y_prob_matrix, model_name, color in zip(all_y_true, all_y_prob, model_names, colors):
        y_true_bin = label_binarize(y_true, classes=range(num_classes))
        
        # Compute ROC curve and AUC for each class
        fpr = dict()
        tpr = dict()
        
        for i in range(num_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_prob_matrix[:, i])
        
        # Compute macro-average ROC curve
        all_fpr = np.unique(np.concatenate([fpr[i] for i in range(num_classes)]))
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(num_classes):
            mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
        mean_tpr /= num_classes
        
        roc_auc = auc(all_fpr, mean_tpr)
        
        plt.plot(all_fpr, mean_tpr, color=color, lw=2.5,
                 label=f'{model_name} (AUC = {roc_auc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves Comparison (Macro-Average)', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_confidence_comparison(all_y_true, all_y_pred, all_y_prob, model_names,
                               save_path='confidence_comparison.pdf'):
    """Compare prediction confidence distributions across models"""
    n_models = len(model_names)
    cols = 2
    rows = (n_models + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(14, 5*rows))
    axes = axes.flatten() if n_models > 1 else [axes]
    
    for idx, (model_name, y_true, y_pred, y_prob_matrix) in enumerate(zip(model_names, all_y_true, all_y_pred, all_y_prob)):
        max_probs = np.max(y_prob_matrix, axis=1)
        correct = (y_true == y_pred)
        
        axes[idx].hist(max_probs[correct], bins=40, alpha=0.6, color='green', 
                      label=f'Correct ({correct.sum()})', density=True, edgecolor='black')
        axes[idx].hist(max_probs[~correct], bins=40, alpha=0.6, color='red', 
                      label=f'Incorrect ({(~correct).sum()})', density=True, edgecolor='black')
        axes[idx].set_xlabel('Max Predicted Probability', fontsize=11)
        axes[idx].set_ylabel('Density', fontsize=11)
        axes[idx].set_title(f'{model_name}', fontsize=12, fontweight='bold')
        axes[idx].legend()
        axes[idx].grid(alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_models, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_topk_comparison(all_y_true, all_y_prob, model_names, save_path='topk_comparison.pdf'):
    """Compare top-k accuracy across models"""
    k_values = [1, 3, 5, 10]
    
    plt.figure(figsize=(10, 7))
    colors = plt.cm.Set3(np.linspace(0, 1, len(model_names)))
    markers = ['o', 's', '^', 'D', 'v', 'p']
    
    for idx, (y_true, y_prob_matrix, model_name, color) in enumerate(zip(all_y_true, all_y_prob, model_names, colors)):
        num_samples = len(y_true)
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
        
        marker = markers[idx % len(markers)]
        plt.plot(valid_k, valid_acc, marker=marker, linewidth=2.5, markersize=10, 
                color=color, label=model_name)
    
    plt.xlabel('k (Top-k Predictions)', fontsize=12)
    plt.ylabel('Top-k Accuracy', fontsize=12)
    plt.title('Top-k Accuracy Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.ylim([0, 1.05])
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def create_statistical_significance_table(all_y_true, all_y_pred, model_names, save_path='pairwise_mcnemar.csv'):
    """Perform McNemar's test for pairwise model comparison"""
    from scipy.stats import chi2
    
    n_models = len(model_names)
    p_values = np.zeros((n_models, n_models))
    
    for i in range(n_models):
        for j in range(n_models):
            if i != j:
                # McNemar's test
                correct_i = (all_y_true[i] == all_y_pred[i])
                correct_j = (all_y_true[j] == all_y_pred[j])
                
                # Contingency table
                n01 = np.sum(correct_i & ~correct_j)  # i correct, j wrong
                n10 = np.sum(~correct_i & correct_j)  # i wrong, j correct
                
                # McNemar statistic with continuity correction
                if (n01 + n10) > 0:
                    mcnemar_stat = (abs(n01 - n10) - 1)**2 / (n01 + n10)
                    p_value = 1 - chi2.cdf(mcnemar_stat, 1)
                else:
                    p_value = 1.0
                
                p_values[i, j] = p_value
    
    # Create DataFrame
    p_df = pd.DataFrame(p_values, index=model_names, columns=model_names)
    p_df = p_df.round(4)
    p_df.to_csv(save_path)
    print(f"Saved: {save_path}")
    
    return p_df


def main(model_files, model_names=None, output_dir='/data/outputs', 
         num_classes=33, file_separator='\t'):
    """
    Compare multiple models
    
    Parameters:
    -----------
    model_files : list of str
        List of file paths to model results (TSV or CSV)
    model_names : list of str, optional
        Names for each model (defaults to Model 1, Model 2, etc.)
    output_dir : str
        Directory to save outputs
    num_classes : int
        Number of classes
    file_separator : str
        File separator ('\t' for TSV, ',' for CSV)
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*70)
    print("MULTI-MODEL COMPARISON ANALYSIS")
    print("="*70)
    print(f"Number of models: {len(model_files)}")
    print(f"Number of classes: {num_classes}")
    print(f"Output directory: {output_dir}\n")
    
    # Default model names
    if model_names is None:
        model_names = [f"Model {i+1}" for i in range(len(model_files))]
    
    # Load all models
    print("Loading model data...")
    all_data = []
    all_y_true = []
    all_y_pred = []
    all_y_prob = []
    all_metrics = {}
    
    for filepath, model_name in zip(model_files, model_names):
        print(f"\nProcessing: {model_name} ({filepath})")
        df = load_model_data(filepath, sep=file_separator)
        y_true, y_pred, y_prob_matrix = extract_predictions(df)
        
        all_data.append(df)
        all_y_true.append(y_true)
        all_y_pred.append(y_pred)
        all_y_prob.append(y_prob_matrix)
        
        # Calculate metrics
        metrics = calculate_all_metrics(y_true, y_pred, y_prob_matrix, num_classes)
        all_metrics[model_name] = metrics
        #print(all_metrics[model_name])
    
    print()
    
    # Create comparison table
    print("Creating comparison table...")
    comparison_df = create_comparison_table(all_metrics, model_names, 
                                           os.path.join(output_dir, 'model_comparison.csv'))
    
    print("\n" + "="*70)
    print("MODEL COMPARISON SUMMARY")
    print("="*70)
    print(comparison_df.to_string())
    print("="*70 + "\n")
    
    # Statistical significance testing
    print("Performing statistical significance tests...")
    create_statistical_significance_table(all_y_true, all_y_pred, model_names,
                                         os.path.join(output_dir, 'mcnemar_pairwise.csv'))
    
    # Generate comparison plots
    print("\nGenerating comparison visualizations...")
    print("-" * 70)
    
    plot_metric_comparison(all_metrics, model_names,
                          os.path.join(output_dir, 'metrics_comparison.pdf'))
    
    plot_confusion_matrices_comparison(all_y_true, all_y_pred, model_names, num_classes,
                                      os.path.join(output_dir, 'confusion_matrices_comparison.pdf'))
    
    plot_per_class_f1_comparison(all_y_true, all_y_pred, model_names, num_classes,
                                os.path.join(output_dir, 'per_class_f1_comparison.pdf'))
    
    plot_roc_comparison(all_y_true, all_y_prob, model_names, num_classes,
                       os.path.join(output_dir, 'roc_comparison.pdf'))
    
    plot_confidence_comparison(all_y_true, all_y_pred, all_y_prob, model_names,
                              os.path.join(output_dir, 'confidence_comparison.pdf'))
    
    plot_topk_comparison(all_y_true, all_y_prob, model_names,
                        os.path.join(output_dir, 'topk_comparison.pdf'))
    
    print("-" * 70)
    print(f"\n✓ Comparison complete! All outputs saved to: {output_dir}")
    print("="*70)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python compare_models.py <model1.tsv> <model2.tsv> ... [options]")
        print("\nOptions:")
        print("  --names 'Name1,Name2,...'  : Custom model names (comma-separated)")
        print("  --classes N                : Number of classes (default: 33)")
        print("  --output DIR               : Output directory")
        print("  --sep SEP                  : File separator (default: '\\t' for TSV)")
        print("\nExample:")
        print("  python compare_models.py model1.tsv model2.tsv model3.tsv \\")
        print("         --names 'BERT,RoBERTa,XLNet' --classes 33")
        sys.exit(1)
    
    # Parse arguments
    model_files = []
    model_names = None
    num_classes = 33
    #output_dir = 'data/outputs'
    file_sep = ','
    
    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg == '--names' and i + 1 < len(sys.argv):
            model_names = sys.argv[i + 1].split(',')
            i += 2
        elif arg == '--classes' and i + 1 < len(sys.argv):
            num_classes = int(sys.argv[i + 1])
            i += 2
        elif arg == '--output' and i + 1 < len(sys.argv):
            output_dir = sys.argv[i + 1]
            i += 2
        elif arg == '--sep' and i + 1 < len(sys.argv):
            file_sep = sys.argv[i + 1]
            i += 2
        else:
            model_files.append(arg)
            i += 1
    
    if len(model_files) < 2:
        print("Error: Please provide at least 2 model files to compare")
        sys.exit(1)
    print("Model files to compare:")
    for model_file in model_files:
        print(f" - {model_file}")
    main(model_files, model_names, output_dir, num_classes, file_sep)
