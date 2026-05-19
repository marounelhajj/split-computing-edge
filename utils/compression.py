"""
Feature compression utilities for split computing.

Implements:
  - Uniform quantization (8-bit, 4-bit)
  - Learned bottleneck autoencoder (Eq. 5 in report)

Table 1 compression strategies:
  Method             | r_k  | Acc loss | Encode | Decode
  -------------------|------|----------|--------|--------
  Quant 8-bit        | 0.50 | ~0       | low    | low
  Quant 4-bit        | 0.25 | low-mod  | low    | low
  Learned bottleneck | 0.10 | moderate | mod    | mod
"""

import torch
import torch.nn as nn
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Uniform quantization
# ---------------------------------------------------------------------------

@dataclass
class QuantizedTensor:
    data: torch.Tensor      # integer tensor
    scale: float
    zero_point: float
    bits: int
    original_shape: tuple
    original_dtype: torch.dtype


def quantize_tensor(x: torch.Tensor, bits: int = 8) -> QuantizedTensor:
    """Quantize a float tensor to `bits`-bit integers."""
    qmin = 0
    qmax = 2 ** bits - 1
    x_min = x.min().item()
    x_max = x.max().item()
    scale = (x_max - x_min) / (qmax - qmin) if x_max != x_min else 1.0
    zero_point = qmin - x_min / scale
    x_int = torch.clamp(torch.round(x / scale + zero_point), qmin, qmax)
    dtype = torch.uint8 if bits <= 8 else torch.int16
    return QuantizedTensor(
        data=x_int.to(dtype),
        scale=scale,
        zero_point=zero_point,
        bits=bits,
        original_shape=tuple(x.shape),
        original_dtype=x.dtype,
    )


def dequantize_tensor(q: QuantizedTensor) -> torch.Tensor:
    """Reconstruct float tensor from quantized representation."""
    return ((q.data.float() - q.zero_point) * q.scale).to(q.original_dtype)


def compression_ratio(bits: int) -> float:
    """Compression ratio relative to float32 (4 bytes)."""
    return bits / 32


def compressed_size_bytes(original_bytes: int, bits: int) -> int:
    """Byte size after quantization (plus minimal overhead for scale/zero)."""
    element_size_bits = bits
    n_elements = original_bytes // 4  # original is float32
    return (n_elements * element_size_bits) // 8 + 8  # +8 for scale/zp


# ---------------------------------------------------------------------------
# Learned bottleneck autoencoder (Eq. 5)
# ---------------------------------------------------------------------------

class LearnedBottleneck(nn.Module):
    """
    Encoder-decoder bottleneck for intermediate feature compression.

    The encoder runs on the device side; the decoder runs on the server side.
    Training minimises L_rec = ||z - z_hat||^2 + lambda * L_task.

    Parameters
    ----------
    in_channels : int
        Number of channels in the intermediate feature map.
    bottleneck_channels : int
        Compressed channel count.  compression_ratio ≈ bottleneck/in_channels.
    spatial_size : int
        Spatial (H=W) dimension of the feature map.
    """

    def __init__(self, in_channels: int, bottleneck_channels: int,
                 spatial_size: int = 4):
        super().__init__()

        # Encoder (device side)
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, bottleneck_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(bottleneck_channels, bottleneck_channels, kernel_size=1),
        )

        # Decoder (server side)
        self.decoder = nn.Sequential(
            nn.Conv2d(bottleneck_channels, in_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
        )

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        return self.encoder(z)

    def decode(self, z_enc: torch.Tensor) -> torch.Tensor:
        return self.decoder(z_enc)

    def forward(self, z: torch.Tensor):
        """Returns (z_enc, z_hat) for training."""
        z_enc = self.encode(z)
        z_hat = self.decode(z_enc)
        return z_enc, z_hat

    def reconstruction_loss(self, z: torch.Tensor, z_hat: torch.Tensor) -> torch.Tensor:
        """Eq. 5: L_rec = ||z - z_hat||^2."""
        return torch.mean((z - z_hat) ** 2)

    def compression_ratio(self, in_channels: int) -> float:
        enc_out = self.encoder[-1].out_channels
        return enc_out / in_channels
