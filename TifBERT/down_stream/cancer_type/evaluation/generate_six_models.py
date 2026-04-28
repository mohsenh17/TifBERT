"""
Generate sample data for 6 different models with varying performance
For testing the multi-model comparison script
"""

import numpy as np
import pandas as pd

def generate_model_results(n_samples=1000, n_classes=33, base_accuracy=0.75, 
                          model_name="Model", output_file=None, seed=None):
    """
    Generate realistic classification results for one model
    
    Parameters:
    -----------
    n_samples : int
        Number of test samples
    n_classes : int
        Number of classes
    base_accuracy : float
        Target accuracy for this model (0.0 to 1.0)
    model_name : str
        Name of the model (for display)
    output_file : str
        Path to save TSV file
    seed : int
        Random seed for reproducibility
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Generate true labels (with some class imbalance)
    class_weights = np.random.dirichlet(np.ones(n_classes) * 2)
    true_labels = np.random.choice(n_classes, size=n_samples, p=class_weights)
    
    # Generate probabilities and predictions
    prob_matrix = np.zeros((n_samples, n_classes))
    predicted_labels = np.zeros(n_samples, dtype=int)
    
    for i in range(n_samples):
        # Generate base probabilities
        probs = np.random.dirichlet(np.ones(n_classes) * 0.5)
        
        # Decide if this prediction will be correct
        if np.random.random() < base_accuracy:
            # Boost probability of true class
            probs[true_labels[i]] *= 15
        else:
            # Boost a different class (misclassification)
            # Sometimes boost nearby classes for realistic confusion
            if np.random.random() < 0.7:
                # Confuse with nearby class
                offset = np.random.choice([-1, 1, -2, 2])
                wrong_class = (true_labels[i] + offset) % n_classes
            else:
                # Random confusion
                wrong_class = np.random.choice([c for c in range(n_classes) if c != true_labels[i]])
            probs[wrong_class] *= 15
        
        # Normalize
        probs = probs / probs.sum()
        prob_matrix[i] = probs
        predicted_labels[i] = np.argmax(probs)
    
    # Create dataframe
    data = {
        'sample_id': range(1, n_samples + 1),
        'true_label': true_labels,
        'predicted_label': predicted_labels,
        'correct': (true_labels == predicted_labels)
    }
    
    # Add probability columns
    for c in range(n_classes):
        data[f'prob_class_{c}'] = prob_matrix[:, c]
    
    df = pd.DataFrame(data)
    
    if output_file:
        df.to_csv(output_file, sep='\t', index=False)
        print(f"✓ {model_name}: Accuracy={np.mean(true_labels == predicted_labels):.3f} → {output_file}")
    
    return df


def generate_six_models():
    """Generate 6 different models with varying performance characteristics"""
    
    print("="*70)
    print("Generating 6 Sample Models for Testing")
    print("="*70)
    print()
    
    # Model configurations
    models = [
        {
            'name': 'BERT',
            'accuracy': 0.84,
            'seed': 42,
            'file': '/home/claude/sample_bert.tsv'
        },
        {
            'name': 'RoBERTa',
            'accuracy': 0.87,  # Best model
            'seed': 43,
            'file': '/home/claude/sample_roberta.tsv'
        },
        {
            'name': 'XLNet',
            'accuracy': 0.81,
            'seed': 44,
            'file': '/home/claude/sample_xlnet.tsv'
        },
        {
            'name': 'ALBERT',
            'accuracy': 0.83,
            'seed': 45,
            'file': '/home/claude/sample_albert.tsv'
        },
        {
            'name': 'DistilBERT',
            'accuracy': 0.79,  # Weakest model
            'seed': 46,
            'file': '/home/claude/sample_distilbert.tsv'
        },
        {
            'name': 'ELECTRA',
            'accuracy': 0.85,  # Second best
            'seed': 47,
            'file': '/home/claude/sample_electra.tsv'
        }
    ]
    
    # Generate all models
    for model_config in models:
        generate_model_results(
            n_samples=1000,
            n_classes=33,
            base_accuracy=model_config['accuracy'],
            model_name=model_config['name'],
            output_file=model_config['file'],
            seed=model_config['seed']
        )
    
    print()
    print("="*70)
    print("Sample Data Generation Complete!")
    print("="*70)
    print()
    print("Now you can run the comparison:")
    print()
    print("python compare_models.py \\")
    print("    sample_bert.tsv sample_roberta.tsv sample_xlnet.tsv \\")
    print("    sample_albert.tsv sample_distilbert.tsv sample_electra.tsv \\")
    print("    --names 'BERT,RoBERTa,XLNet,ALBERT,DistilBERT,ELECTRA'")
    print()
    
    return models


if __name__ == "__main__":
    generate_six_models()
