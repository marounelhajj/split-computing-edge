"""
Bandwidth simulation for split computing latency analysis.

Models the transmission term r_k * S_k / B from Eq. (1):
  T_E2E(k) = T_head(k) + T_net + (r_k * S_k / B) + T_tail(k)

Bandwidth scenarios from the paper (Section 9.1):
  Low    = 2   Mbps  (congested IoT)
  Medium = 20  Mbps  (WiFi)
  High   = 100 Mbps  (wired edge)
"""

import time
from enum import Enum


class BandwidthScenario(str, Enum):
    LOW = "Low"        # 2 Mbps
    MEDIUM = "Medium"  # 20 Mbps
    HIGH = "High"      # 100 Mbps


BANDWIDTH_MBPS = {
    BandwidthScenario.LOW: 2.0,
    BandwidthScenario.MEDIUM: 20.0,
    BandwidthScenario.HIGH: 100.0,
}

# Fixed network round-trip overhead (ms) — independent of payload size
T_NET_MS = 8.0


def transmission_latency_ms(size_bytes: int, bandwidth_mbps: float,
                             compression_ratio: float = 1.0) -> float:
    """
    Compute transmission latency (ms) for a feature tensor.

    Parameters
    ----------
    size_bytes : int
        Original feature size in bytes.
    bandwidth_mbps : float
        Available bandwidth in megabits per second.
    compression_ratio : float
        r_k in (0, 1].  Compressed size = size_bytes * compression_ratio.

    Returns
    -------
    float
        Transmission time in milliseconds.
    """
    compressed_bytes = size_bytes * compression_ratio
    bits = compressed_bytes * 8
    bandwidth_bps = bandwidth_mbps * 1e6
    return (bits / bandwidth_bps) * 1000.0  # → ms


class BandwidthSimulator:
    """
    Simulates end-to-end latency for a split-computing system.

    T_E2E = T_head + T_net + T_tx + T_tail
    """

    def __init__(self, scenario: BandwidthScenario = BandwidthScenario.MEDIUM):
        self.scenario = scenario
        self.bandwidth_mbps = BANDWIDTH_MBPS[scenario]
        self.t_net_ms = T_NET_MS

    def end_to_end_latency_ms(self,
                               t_head_ms: float,
                               t_tail_ms: float,
                               feature_size_bytes: int,
                               compression_ratio: float = 1.0) -> float:
        t_tx = transmission_latency_ms(
            feature_size_bytes, self.bandwidth_mbps, compression_ratio
        )
        return t_head_ms + self.t_net_ms + t_tx + t_tail_ms

    def transmission_ms(self, feature_size_bytes: int,
                        compression_ratio: float = 1.0) -> float:
        return transmission_latency_ms(
            feature_size_bytes, self.bandwidth_mbps, compression_ratio
        )

    def __repr__(self) -> str:
        return (f"BandwidthSimulator(scenario={self.scenario.value}, "
                f"bw={self.bandwidth_mbps} Mbps)")
