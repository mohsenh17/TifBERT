import torch
import torch.nn as nn
import torch.nn.functional as F


class EmbeddingAggregator(nn.Module):
    """Aggregates multiple window embeddings into a single representation"""
    
    def __init__(self, embedding_dim=768, aggregation='attention'):
        super().__init__()
        self.aggregation = aggregation
        self.embedding_dim = embedding_dim
        
        if aggregation == 'attention':
            self.attention = nn.Sequential(
                nn.Linear(embedding_dim, embedding_dim // 2),
                nn.Tanh(),
                nn.Linear(embedding_dim // 2, 1)
            )
        elif aggregation == 'transformer':
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=8,
                dim_feedforward=2048,
                dropout=0.1,
                batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
    
    def forward(self, embeddings):
        """
        Args:
            embeddings: (batch_size, num_windows, embedding_dim)
        Returns:
            aggregated: (batch_size, embedding_dim)
        """
        if self.aggregation == 'mean':
            return embeddings.mean(dim=1)
        
        elif self.aggregation == 'max':
            return embeddings.max(dim=1)[0]
        
        elif self.aggregation == 'attention':
            # Compute attention weights
            attn_weights = self.attention(embeddings)  # (batch_size, num_windows, 1)
            attn_weights = F.softmax(attn_weights, dim=1)
            
            # Weighted sum
            aggregated = (embeddings * attn_weights).sum(dim=1)
            return aggregated
        
        elif self.aggregation == 'transformer':
            # Use transformer encoder
            transformed = self.transformer(embeddings)
            # Use mean pooling of transformed embeddings
            return transformed.mean(dim=1)
        
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation}")


class CancerTypeClassifier(nn.Module):
    """MLP classifier for cancer type prediction"""
    
    def __init__(
        self,
        embedding_dim=768,
        num_classes=33,
        hidden_dims=[512, 256],
        dropout=0.3,
        aggregation='attention',
        use_cls=True,
        use_mean=True
    ):
        """
        Args:
            embedding_dim: Dimension of input embeddings (768 for BERT)
            num_classes: Number of cancer types (0-32 = 33 classes)
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout probability
            aggregation: How to aggregate window embeddings ('mean', 'max', 'attention', 'transformer')
            use_cls: Whether to use CLS embeddings
            use_mean: Whether to use mean embeddings
        """
        super().__init__()
        
        self.use_cls = use_cls
        self.use_mean = use_mean
        self.aggregation = aggregation
        
        # Aggregators for CLS and mean embeddings
        if use_cls:
            self.cls_aggregator = EmbeddingAggregator(embedding_dim, aggregation)
        if use_mean:
            self.mean_aggregator = EmbeddingAggregator(embedding_dim, aggregation)
        
        # Calculate input dimension for MLP
        mlp_input_dim = 0
        if use_cls:
            mlp_input_dim += embedding_dim
        if use_mean:
            mlp_input_dim += embedding_dim
        
        # Build MLP classifier
        layers = []
        prev_dim = mlp_input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.classifier = nn.Sequential(*layers)
    
    def forward(self, cls_embeddings=None, mean_embeddings=None):
        """
        Args:
            cls_embeddings: (batch_size, num_windows, embedding_dim) or None
            mean_embeddings: (batch_size, num_windows, embedding_dim) or None
        Returns:
            logits: (batch_size, num_classes)
        """
        aggregated_features = []
        
        if self.use_cls and cls_embeddings is not None:
            cls_agg = self.cls_aggregator(cls_embeddings)
            aggregated_features.append(cls_agg)
        
        if self.use_mean and mean_embeddings is not None:
            mean_agg = self.mean_aggregator(mean_embeddings)
            aggregated_features.append(mean_agg)
        
        # Concatenate features
        if len(aggregated_features) == 0:
            raise ValueError("At least one of cls_embeddings or mean_embeddings must be provided")
        
        combined = torch.cat(aggregated_features, dim=1)
        
        # Pass through classifier
        logits = self.classifier(combined)
        return logits


def create_model(config):
    """Factory function to create model from config"""
    return CancerTypeClassifier(
        embedding_dim=config.get('embedding_dim', 768),
        num_classes=config.get('num_classes', 33),
        hidden_dims=config.get('hidden_dims', [512, 256]),
        dropout=config.get('dropout', 0.3),
        aggregation=config.get('aggregation', 'attention'),
        use_cls=config.get('use_cls', True),
        use_mean=config.get('use_mean', True)
    )


if __name__ == "__main__":
    # Test the model
    batch_size = 4
    num_windows = 40
    embedding_dim = 768
    num_classes = 33
    
    # Create dummy data
    cls_emb = torch.randn(batch_size, num_windows, embedding_dim)
    mean_emb = torch.randn(batch_size, num_windows, embedding_dim)
    
    # Test different configurations
    for agg in ['mean', 'max', 'attention', 'transformer']:
        print(f"\nTesting {agg} aggregation:")
        model = CancerTypeClassifier(
            embedding_dim=embedding_dim,
            num_classes=num_classes,
            aggregation=agg
        )
        
        logits = model(cls_emb, mean_emb)
        print(f"Output shape: {logits.shape}")
        print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")