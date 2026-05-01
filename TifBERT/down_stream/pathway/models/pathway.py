import torch
import torch.nn as nn
import torch.nn.functional as F


class EmbeddingAggregator(nn.Module):
    """Identical to the one in SurvivalModel / CancerTypeClassifier."""

    def __init__(self, embedding_dim=768, aggregation='attention'):
        super().__init__()
        self.aggregation   = aggregation
        self.embedding_dim = embedding_dim

        if aggregation == 'attention':
            self.attention = nn.Sequential(
                nn.Linear(embedding_dim, embedding_dim // 2),
                nn.Tanh(),
                nn.Linear(embedding_dim // 2, 1)
            )
        elif aggregation == 'transformer':
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embedding_dim, nhead=8,
                dim_feedforward=2048, dropout=0.1, batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

    def forward(self, embeddings):
        """embeddings: (B, W, D) → (B, D)"""
        if self.aggregation == 'mean':
            return embeddings.mean(dim=1)
        elif self.aggregation == 'max':
            return embeddings.max(dim=1)[0]
        elif self.aggregation == 'attention':
            w = F.softmax(self.attention(embeddings), dim=1)
            return (embeddings * w).sum(dim=1)
        elif self.aggregation == 'transformer':
            return self.transformer(embeddings).mean(dim=1)
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")


class PathwayRegressionModel(nn.Module):
    """
    Multi-output regression model for pathway activity prediction.

    Architecture:
        EmbeddingAggregator(CLS)  ──┐
                                     ├─► concat ─► MLP backbone ─► linear ─► (B, num_pathways)
        EmbeddingAggregator(mean) ──┘

    The backbone compresses 768*2 → hidden_dims, then the head expands
    to num_pathways (e.g. 1387 ssGSEA scores).

    An intermediate expansion layer (768 → 1024) is inserted before the
    final output projection to ease the 768 → 1387 expansion.
    """

    def __init__(
        self,
        embedding_dim: int  = 768,
        num_pathways:  int  = 1387,
        hidden_dims:   list = [512, 256],
        expansion_dim: int  = 1024,
        dropout:       float = 0.3,
        aggregation:   str  = 'attention',
        use_cls:       bool = True,
        use_mean:      bool = True,
    ):
        super().__init__()
        assert use_cls or use_mean, "Need at least one of use_cls / use_mean"

        self.use_cls      = use_cls
        self.use_mean     = use_mean
        self.num_pathways = num_pathways

        if use_cls:
            self.cls_aggregator  = EmbeddingAggregator(embedding_dim, aggregation)
        if use_mean:
            self.mean_aggregator = EmbeddingAggregator(embedding_dim, aggregation)

        mlp_in = (embedding_dim if use_cls else 0) + (embedding_dim if use_mean else 0)

        # ── Shared MLP backbone (compression) ─────────────────────────────────
        layers, prev = [], mlp_in
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout)
            ]
            prev = h
        self.backbone = nn.Sequential(*layers)

        # ── Expansion head: prev → expansion_dim → num_pathways ───────────────
        # Two-step expansion is easier to optimise than a single large projection
        self.head = nn.Sequential(
            nn.Linear(prev, expansion_dim),
            nn.BatchNorm1d(expansion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(expansion_dim, num_pathways)   # no activation: raw regression
        )

    def forward(self, cls_embeddings=None, mean_embeddings=None):
        """
        Args:
            cls_embeddings  : (B, W, D) or None
            mean_embeddings : (B, W, D) or None
        Returns:
            predictions : (B, num_pathways)  — raw predicted ssGSEA scores
        """
        parts = []
        if self.use_cls  and cls_embeddings  is not None:
            parts.append(self.cls_aggregator(cls_embeddings))
        if self.use_mean and mean_embeddings is not None:
            parts.append(self.mean_aggregator(mean_embeddings))

        x = torch.cat(parts, dim=1)   # (B, mlp_in)
        x = self.backbone(x)          # (B, hidden_dims[-1])
        return self.head(x)           # (B, num_pathways)


class PathwayMSELoss(nn.Module):
    """
    Mean squared error averaged over all pathways and samples.

        L = (1 / P) * Σ_p MSE(ŷ_p, y_p)

    Pathway scores are expected to be pre-normalised (z-scored) before
    training so that no single high-variance pathway dominates the loss.
    """

    def forward(self, predictions, targets):
        """
        Args:
            predictions : (B, P)  model output
            targets     : (B, P)  observed ssGSEA scores
        Returns:
            scalar loss
        """
        return F.mse_loss(predictions, targets)


def create_pathway_model(config: dict) -> PathwayRegressionModel:
    return PathwayRegressionModel(
        embedding_dim = config.get('embedding_dim',  768),
        num_pathways  = config.get('num_pathways',  1387),
        hidden_dims   = config.get('hidden_dims',   [512, 256]),
        expansion_dim = config.get('expansion_dim', 1024),
        dropout       = config.get('dropout',        0.3),
        aggregation   = config.get('aggregation',   'attention'),
        use_cls       = config.get('use_cls',        True),
        use_mean      = config.get('use_mean',       True),
    )
