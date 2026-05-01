import torch
import torch.nn as nn
import torch.nn.functional as F


class EmbeddingAggregator(nn.Module):
    """Identical to the one in CancerTypeClassifier — no changes needed."""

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


class SurvivalModel(nn.Module):
    """
    Deep Cox PH model.

    Architecture:
        EmbeddingAggregator(CLS)  ──┐
                                     ├─► concat ─► MLP ─► scalar log-risk θ
        EmbeddingAggregator(mean) ──┘

    Single-endpoint : returns (B,) tensor
    Multi-task      : returns list of (B,) tensors → [OS, PFI, DSS, DFI]
    """

    ENDPOINT_NAMES = ['OS', 'PFI', 'DSS', 'DFI']

    def __init__(
        self,
        embedding_dim: int = 768,
        hidden_dims: list  = [512, 256, 128],
        dropout: float     = 0.3,
        aggregation: str   = 'attention',
        use_cls: bool      = True,
        use_mean: bool     = True,
        num_endpoints: int = 1,    # 1 = single endpoint; 4 = multi-task
    ):
        super().__init__()
        assert use_cls or use_mean, "Need at least one of use_cls / use_mean"

        self.use_cls       = use_cls
        self.use_mean      = use_mean
        self.num_endpoints = num_endpoints

        if use_cls:
            self.cls_aggregator  = EmbeddingAggregator(embedding_dim, aggregation)
        if use_mean:
            self.mean_aggregator = EmbeddingAggregator(embedding_dim, aggregation)

        mlp_in = (embedding_dim if use_cls else 0) + (embedding_dim if use_mean else 0)

        # Shared MLP backbone — same structure as CancerTypeClassifier
        layers, prev = [], mlp_in
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.backbone = nn.Sequential(*layers)

        # Output head(s): one scalar log-risk per endpoint
        if num_endpoints == 1:
            self.head = nn.Linear(prev, 1)
        else:
            self.heads = nn.ModuleList([nn.Linear(prev, 1) for _ in range(num_endpoints)])

    def forward(self, cls_embeddings=None, mean_embeddings=None):
        parts = []
        if self.use_cls  and cls_embeddings  is not None:
            parts.append(self.cls_aggregator(cls_embeddings))
        if self.use_mean and mean_embeddings is not None:
            parts.append(self.mean_aggregator(mean_embeddings))

        x = torch.cat(parts, dim=1)
        x = self.backbone(x)

        if self.num_endpoints == 1:
            return self.head(x).squeeze(1)               # (B,)
        return [h(x).squeeze(1) for h in self.heads]    # list[(B,), ...]


class CoxPHLoss(nn.Module):
    """
    Negative Cox partial log-likelihood (Breslow tie-handling).

        L = -1/n_events * Σ_{i:event=1} [ θ_i  −  log Σ_{j:t_j≥t_i} exp(θ_j) ]

    Args:
        log_risk : (B,)  raw model output (log-hazard ratio, NOT sigmoid'd)
        time     : (B,)  observed time in days
        event    : (B,)  1 = event occurred, 0 = censored
    """

    def forward(self, log_risk, time, event):
        if event.sum() == 0:
            return log_risk.sum() * 0.0  # no events in batch → zero loss, keep graph

        order       = torch.argsort(time, descending=True)
        log_risk    = log_risk[order]
        event       = event[order]
        log_cum_exp = torch.logcumsumexp(log_risk, dim=0)
        uncensored  = event.bool()
        return -(log_risk[uncensored] - log_cum_exp[uncensored]).mean()


def create_survival_model(config: dict) -> SurvivalModel:
    return SurvivalModel(
        embedding_dim  = config.get('embedding_dim', 768),
        hidden_dims    = config.get('hidden_dims', [512, 256, 128]),
        dropout        = config.get('dropout', 0.3),
        aggregation    = config.get('aggregation', 'attention'),
        use_cls        = config.get('use_cls', True),
        use_mean       = config.get('use_mean', True),
        num_endpoints  = config.get('num_endpoints', 1),
    )