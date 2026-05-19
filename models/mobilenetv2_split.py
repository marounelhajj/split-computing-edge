"""
MobileNetV2 adapted for split computing on CIFAR-10.

The model can be partitioned at any of the bottleneck blocks so that
a device-side head computes up to layer k and a server-side tail
completes inference from the intermediate feature z.
"""

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


# Bottleneck block indices available as split points (0-indexed into features)
SPLIT_POINTS = [2, 5, 9, 14, 18]


class HeadNetwork(nn.Module):
    """Device-side head: features[0 .. split_layer] inclusive."""

    def __init__(self, feature_layers: nn.Sequential):
        super().__init__()
        self.layers = feature_layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TailNetwork(nn.Module):
    """Server-side tail: features[split_layer+1 ..] + pool + classifier."""

    def __init__(self, feature_layers: nn.Sequential,
                 avgpool: nn.Module, classifier: nn.Sequential):
        super().__init__()
        self.layers = feature_layers
        self.avgpool = avgpool
        self.classifier = classifier

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.layers(z)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class SplitMobileNetV2(nn.Module):
    """
    MobileNetV2 with split-computing support for CIFAR-10.

    The first convolution stride is set to 1 (instead of 2) so that
    the 32×32 input is not down-sampled too aggressively.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        base = mobilenet_v2(weights=None)

        # Adapt for CIFAR-10 small images: stride-1 first conv
        first_conv = base.features[0][0]
        base.features[0][0] = nn.Conv2d(
            first_conv.in_channels,
            first_conv.out_channels,
            kernel_size=3, stride=1, padding=1, bias=False
        )

        # Replace classifier head
        base.classifier[1] = nn.Linear(base.last_channel, num_classes)

        self.features = base.features      # Sequential of 19 blocks (0-18)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = base.classifier

    # ------------------------------------------------------------------
    # Split helpers
    # ------------------------------------------------------------------

    def get_head(self, split_layer: int) -> HeadNetwork:
        """Return the head up to and including features[split_layer]."""
        layers = nn.Sequential(*list(self.features)[: split_layer + 1])
        return HeadNetwork(layers)

    def get_tail(self, split_layer: int) -> TailNetwork:
        """Return the tail starting at features[split_layer+1]."""
        layers = nn.Sequential(*list(self.features)[split_layer + 1 :])
        return TailNetwork(layers, self.avgpool, self.classifier)

    def feature_size_bytes(self, split_layer: int,
                           device: torch.device | str = "cpu") -> int:
        """
        Run a dummy forward pass through the head and return the number
        of bytes in the intermediate feature tensor (float32).
        """
        dummy = torch.zeros(1, 3, 32, 32, device=device)
        head = self.get_head(split_layer).to(device)
        head.eval()
        with torch.no_grad():
            z = head(dummy)
        return z.numel() * z.element_size()  # bytes

    def feature_shape(self, split_layer: int,
                      device: torch.device | str = "cpu") -> tuple:
        dummy = torch.zeros(1, 3, 32, 32, device=device)
        head = self.get_head(split_layer).to(device)
        head.eval()
        with torch.no_grad():
            z = head(dummy)
        return tuple(z.shape)

    # ------------------------------------------------------------------
    # Full forward (for training)
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)
