"""
DistilBERT with early-exit classifiers for binary sentiment classification (SST-2).

A lightweight linear classifier is attached after each of the 6 attention layers.
Inference uses entropy-based stopping: exit if H(p_i) <= eta (Eq. 2, entropy variant).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DistilBertModel, DistilBertConfig


def _entropy(probs: torch.Tensor) -> torch.Tensor:
    """Shannon entropy of a probability vector (batched)."""
    eps = 1e-9
    return -(probs * (probs + eps).log()).sum(dim=-1)


class EarlyExitDistilBERT(nn.Module):
    """
    DistilBERT (6-layer) with per-layer early-exit linear classifiers.

    Parameters
    ----------
    num_labels : int
        Number of output classes (2 for SST-2).
    entropy_threshold : float
        Stop if H(softmax(logits)) <= eta.  Lower = more conservative.
    """

    def __init__(self, num_labels: int = 2, entropy_threshold: float = 0.3):
        super().__init__()
        self.num_labels = num_labels
        self.entropy_threshold = entropy_threshold

        config = DistilBertConfig.from_pretrained("distilbert-base-uncased")
        self.distilbert = DistilBertModel.from_pretrained(
            "distilbert-base-uncased", config=config
        )
        hidden = config.hidden_size  # 768

        # One classifier per transformer layer (6 total)
        self.exit_classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, hidden // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden // 2, num_labels),
            )
            for _ in range(config.n_layers)
        ])
        self.n_layers = config.n_layers

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _cls_pooled(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """Return the [CLS] token representation."""
        return hidden_state[:, 0, :]

    # ------------------------------------------------------------------
    # Training forward: returns list of logits for all exits
    # ------------------------------------------------------------------

    def forward_train(self, input_ids: torch.Tensor,
                      attention_mask: torch.Tensor) -> list[torch.Tensor]:
        embedding_output = self.distilbert.embeddings(input_ids)
        hidden = embedding_output
        logits_list = []

        for layer_idx, layer in enumerate(self.distilbert.transformer.layer):
            hidden = layer(hidden, attn_mask=attention_mask)[0]
            cls = self._cls_pooled(hidden)
            logits_list.append(self.exit_classifiers[layer_idx](cls))

        return logits_list

    # ------------------------------------------------------------------
    # Training loss: uniform average over all exits
    # ------------------------------------------------------------------

    def joint_loss(self, logits_list: list[torch.Tensor],
                   labels: torch.Tensor) -> torch.Tensor:
        loss = torch.tensor(0.0, device=labels.device)
        for logits in logits_list:
            loss = loss + F.cross_entropy(logits, labels)
        return loss / len(logits_list)

    # ------------------------------------------------------------------
    # Inference with entropy-based early stopping
    # ------------------------------------------------------------------

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                return_exit_layer: bool = False):
        """
        Returns (logits, exit_layer_index) if return_exit_layer else logits.
        exit_layer_index is 0-based (0 = after layer 1).
        """
        embedding_output = self.distilbert.embeddings(input_ids)
        hidden = embedding_output

        for layer_idx, layer in enumerate(self.distilbert.transformer.layer):
            hidden = layer(hidden, attn_mask=attention_mask)[0]
            cls = self._cls_pooled(hidden)
            logits = self.exit_classifiers[layer_idx](cls)
            probs = F.softmax(logits, dim=-1)
            h = _entropy(probs)

            if h.item() <= self.entropy_threshold:
                if return_exit_layer:
                    return logits, layer_idx
                return logits

        # No early exit — return last layer output
        if return_exit_layer:
            return logits, self.n_layers - 1
        return logits
