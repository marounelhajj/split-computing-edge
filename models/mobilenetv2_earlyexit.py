"""
MobileNetV2 with early-exit classifiers for CIFAR-10.

Two intermediate exits are attached at bottleneck blocks 9 and 14.
Training uses a weighted sum of cross-entropy losses (Eq. 7 in report).
Inference uses confidence-based stopping (Eq. 2).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2


# (exit_block_index, loss_weight)
DEFAULT_EXITS = [(9, 0.2), (14, 0.3)]
FINAL_WEIGHT = 0.5


class ExitHead(nn.Module):
    """Lightweight classifier attached to an intermediate feature map."""

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(in_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class EarlyExitMobileNetV2(nn.Module):
    """
    MobileNetV2 with configurable early-exit heads.

    Parameters
    ----------
    num_classes : int
    exit_config : list of (block_index, loss_weight)
        Intermediate exits.  Block index refers to features[block_index].
    final_weight : float
        Loss weight for the final (full) exit.
    """

    def __init__(self,
                 num_classes: int = 10,
                 exit_config: list[tuple[int, float]] = DEFAULT_EXITS,
                 final_weight: float = FINAL_WEIGHT):
        super().__init__()

        self.exit_config = sorted(exit_config, key=lambda t: t[0])
        self.final_weight = final_weight

        base = mobilenet_v2(weights=None)
        # Adapt for CIFAR-10
        first_conv = base.features[0][0]
        base.features[0][0] = nn.Conv2d(
            first_conv.in_channels, first_conv.out_channels,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        base.classifier[1] = nn.Linear(base.last_channel, num_classes)

        self.features = base.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = base.classifier
        self.num_classes = num_classes

        # Build exit heads (probe channel count via a dummy pass)
        self.exit_heads = nn.ModuleDict()
        self._build_exit_heads()

    def _build_exit_heads(self):
        dummy = torch.zeros(1, 3, 32, 32)
        with torch.no_grad():
            for i, (block_idx, _) in enumerate(self.exit_config):
                out = nn.Sequential(*list(self.features)[: block_idx + 1])(dummy)
                in_ch = out.shape[1]
                self.exit_heads[f"exit_{i}"] = ExitHead(in_ch, self.num_classes)

    # ------------------------------------------------------------------
    # Training forward: returns list of logits (one per exit + final)
    # ------------------------------------------------------------------

    def forward_train(self, x: torch.Tensor) -> list[torch.Tensor]:
        logits_list = []
        out = x
        exit_blocks = {cfg[0]: i for i, cfg in enumerate(self.exit_config)}

        for block_idx, block in enumerate(self.features):
            out = block(out)
            if block_idx in exit_blocks:
                ei = exit_blocks[block_idx]
                logits_list.append(self.exit_heads[f"exit_{ei}"](out))

        # Final exit
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        logits_list.append(self.classifier(out))
        return logits_list

    # ------------------------------------------------------------------
    # Joint training loss (Eq. 7)
    # ------------------------------------------------------------------

    def joint_loss(self, logits_list: list[torch.Tensor],
                   targets: torch.Tensor) -> torch.Tensor:
        weights = [cfg[1] for cfg in self.exit_config] + [self.final_weight]
        loss = torch.tensor(0.0, device=targets.device)
        for logits, w in zip(logits_list, weights):
            loss = loss + w * F.cross_entropy(logits, targets)
        return loss

    # ------------------------------------------------------------------
    # Inference with confidence-based early stopping (Eq. 2)
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor,
                threshold: float = 0.90,
                return_exit_index: bool = False):
        """
        Returns (predictions, exit_index) if return_exit_index else predictions.
        exit_index == len(exit_config) means the final exit was used.
        """
        out = x
        exit_blocks = {cfg[0]: i for i, cfg in enumerate(self.exit_config)}

        for block_idx, block in enumerate(self.features):
            out = block(out)
            if block_idx in exit_blocks:
                ei = exit_blocks[block_idx]
                logits = self.exit_heads[f"exit_{ei}"](out)
                probs = F.softmax(logits, dim=-1)
                if probs.max(dim=-1).values.item() >= threshold:
                    if return_exit_index:
                        return logits, ei
                    return logits

        # Final exit
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        logits = self.classifier(out)
        final_idx = len(self.exit_config)
        if return_exit_index:
            return logits, final_idx
        return logits

    # ------------------------------------------------------------------
    # Compute cost per exit (FLOPs proxy: cumulative block index)
    # ------------------------------------------------------------------

    def flops_at_exit(self, exit_index: int) -> int:
        """
        Rough FLOPs proxy: sum of parameter counts up to the exit point.
        Used only for relative comparisons.
        """
        if exit_index < len(self.exit_config):
            block_idx = self.exit_config[exit_index][0]
        else:
            block_idx = len(self.features) - 1

        params = sum(
            p.numel()
            for b in list(self.features)[: block_idx + 1]
            for p in b.parameters()
        )
        return params
