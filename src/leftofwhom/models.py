"""The two neural models trained during the internship (August 2025), unchanged.

Both read a direction word and the 39 geometric features, and output two probabilities:
P(the word is true from the camera) and P(the word is true from B's point of view).

* ``DualHeadTextPOVBERT``: BERT-base encodes the word; the features are projected to 768-d,
  fused with BERT's pooled output, then a 2-layer Transformer attends over [fused token, word tokens].
* ``SimpleConcat``: same fusion, but the word goes through a plain embedding table instead of BERT.

The text input is always a single word out of four, so BERT has little to add: in practice it
learns four vectors. ``SimpleConcat`` reaches the same accuracy with a third of the parameters,
which is one of the lessons of the project.

Requires ``torch`` and ``transformers`` (not needed for the rest of the repository).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DualHeadTextPOVBERT(nn.Module):
    def __init__(self, text_dim: int = 768, pov_dim: int = 39):
        super().__init__()
        from transformers import BertModel

        self.text_encoder = BertModel.from_pretrained("bert-base-uncased")
        self.pov_projection = nn.Linear(pov_dim, text_dim)
        self.combined_projection = nn.Sequential(nn.Linear(text_dim * 2, text_dim), nn.Dropout(0.3))
        self.multimodal_layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=text_dim, nhead=8, dim_feedforward=2048, dropout=0.2,
                                       batch_first=True), num_layers=2)
        self.ego_head = nn.Linear(text_dim, 1)
        self.exo_head = nn.Linear(text_dim, 1)

    def forward(self, input_ids, attention_mask, pov_features):
        out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        fused = torch.cat([out.pooler_output, self.pov_projection(pov_features)], dim=1)
        fused = self.combined_projection(fused).unsqueeze(1)
        seq = torch.cat([fused, out.last_hidden_state], dim=1)
        mask = torch.cat([torch.ones(input_ids.size(0), 1, device=input_ids.device), attention_mask], dim=1)
        h = self.multimodal_layers(seq, src_key_padding_mask=(mask == 0))[:, 0, :]
        return torch.sigmoid(self.ego_head(h).squeeze(-1)), torch.sigmoid(self.exo_head(h).squeeze(-1))


class SimpleConcat(nn.Module):
    def __init__(self, vocab_size: int = 30522, text_dim: int = 768, pov_dim: int = 39,
                 nhead: int = 8, max_len: int = 128):
        super().__init__()
        self.text_embedding = nn.Embedding(vocab_size, text_dim, padding_idx=0)
        self.positional_encoding = nn.Embedding(max_len, text_dim)
        self.pov_projection = nn.Linear(pov_dim, text_dim)
        self.token_type_embeddings = nn.Embedding(2, text_dim)
        layer = nn.TransformerEncoderLayer(d_model=text_dim, nhead=nhead, dim_feedforward=text_dim * 4,
                                           dropout=0.1, activation="gelu", batch_first=True)
        self.fusion_transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.ego_head = nn.Linear(text_dim, 1)
        self.exo_head = nn.Linear(text_dim, 1)

    def forward(self, input_ids, attention_mask, pov_features):
        b, n = input_ids.shape
        pos = torch.arange(n, device=input_ids.device).unsqueeze(0)
        t = (self.text_embedding(input_ids) + self.positional_encoding(pos)
             + self.token_type_embeddings(torch.zeros_like(input_ids)))
        p = (self.pov_projection(pov_features).unsqueeze(1)
             + self.token_type_embeddings(torch.ones(b, 1, dtype=torch.long, device=input_ids.device)))
        seq = torch.cat([t, p], dim=1)
        mask = torch.cat([attention_mask, torch.ones(b, 1, device=input_ids.device)], dim=1)
        h = self.fusion_transformer(seq, src_key_padding_mask=(mask == 0))[:, 0, :]
        return torch.sigmoid(self.ego_head(h).squeeze(-1)), torch.sigmoid(self.exo_head(h).squeeze(-1))


def focal_loss(pred: torch.Tensor, target: torch.Tensor, gamma: float = 2.0, alpha: float = 0.25) -> torch.Tensor:
    """Focal loss on a sigmoid output, as written in the training notebook."""
    bce = nn.functional.binary_cross_entropy(pred, target, reduction="none")
    pt = torch.exp(-bce)
    return (alpha * (1 - pt) ** gamma * bce).mean()


def dual_head_loss(p_ego: torch.Tensor, p_exo: torch.Tensor, y_ego: torch.Tensor, y_exo: torch.Tensor,
                   both_weight: float = 1.5) -> torch.Tensor:
    """One focal term per head, plus a term on P(ego)·P(exo) so that "both" is not neglected."""
    both = torch.clamp(p_ego * p_exo, min=1e-8)
    return (focal_loss(p_ego, y_ego) + focal_loss(p_exo, y_exo)
            + both_weight * focal_loss(both, y_ego * y_exo, alpha=0.5))
