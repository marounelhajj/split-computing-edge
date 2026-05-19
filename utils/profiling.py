"""
Lightweight profiling utilities for split computing experiments.

Measures:
  - Wall-clock inference latency (ms)
  - Parameter count as a FLOPs proxy
  - Feature tensor sizes
"""

import time
import torch
import torch.nn as nn
from contextlib import contextmanager


@contextmanager
def timer():
    """Context manager that yields elapsed milliseconds."""
    state = {"elapsed_ms": 0.0}
    start = time.perf_counter()
    try:
        yield state
    finally:
        state["elapsed_ms"] = (time.perf_counter() - start) * 1000.0


def measure_latency_ms(model: nn.Module, inputs,
                       n_warmup: int = 5, n_runs: int = 50,
                       device: str = "cpu") -> float:
    """
    Measure median inference latency over n_runs forward passes.

    Parameters
    ----------
    model : nn.Module
    inputs : tensor or tuple of tensors passed to model.forward()
    n_warmup : int
    n_runs : int
    device : str

    Returns
    -------
    float : median latency in milliseconds
    """
    model = model.to(device).eval()
    if isinstance(inputs, torch.Tensor):
        inputs = inputs.to(device)
        call_fn = lambda: model(inputs)
    else:
        inputs = tuple(t.to(device) for t in inputs)
        call_fn = lambda: model(*inputs)

    # Warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            call_fn()

    # Measure
    latencies = []
    with torch.no_grad():
        for _ in range(n_runs):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            call_fn()
            if device == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - start) * 1000.0)

    latencies.sort()
    return latencies[len(latencies) // 2]  # median


def count_params(model: nn.Module) -> int:
    """Total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_flops(model: nn.Module, input_shape: tuple = (1, 3, 32, 32),
                device: str = "cpu") -> int:
    """
    Approximate MACs via a hook-based counter for Conv2d and Linear layers.
    Returns total multiply-accumulate operations.
    """
    total_macs = [0]

    def conv_hook(module, inp, out):
        batch = out.shape[0]
        out_h, out_w = out.shape[2], out.shape[3]
        in_ch = module.in_channels
        kH, kW = module.kernel_size
        groups = module.groups
        macs = batch * (in_ch // groups) * kH * kW * out.shape[1] * out_h * out_w
        total_macs[0] += macs

    def linear_hook(module, inp, out):
        batch = out.shape[0]
        total_macs[0] += batch * module.in_features * module.out_features

    hooks = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    model = model.to(device).eval()
    dummy = torch.zeros(*input_shape, device=device)
    with torch.no_grad():
        model(dummy)

    for h in hooks:
        h.remove()

    return total_macs[0]


def feature_size_kb(tensor: torch.Tensor) -> float:
    """Return size of a tensor in KB (float32 baseline)."""
    return tensor.numel() * 4 / 1024  # float32 = 4 bytes
