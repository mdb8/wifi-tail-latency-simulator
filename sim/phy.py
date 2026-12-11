"""802.11ax timing constants and frame durations.

All times are in microseconds. The PHY is fixed for every station:
20 MHz channel, 1 spatial stream, HE-MCS9, 0.8 us guard interval
(114.7 Mbps), single-user PPDU. ACKs use the 24 Mbps legacy OFDM rate.
Only frame durations depend on these choices; state them in the paper.
"""
import math

SLOT = 9.0          # us
SIFS = 16.0         # us
DIFS = SIFS + 2 * SLOT   # 34 us

# HE SU PPDU preamble: L-STF 8 + L-LTF 8 + L-SIG 4 + RL-SIG 4
# + HE-SIG-A 8 + HE-STF 4 + one HE-LTF 8  = 44 us
HE_PREAMBLE = 44.0
HE_SYMBOL = 13.6    # 12.8 us symbol + 0.8 us GI
HE_MCS9_RATE = 114.7e6  # bit/s, 20 MHz, 1 SS, 0.8 us GI

LEGACY_PREAMBLE = 20.0   # L-STF + L-LTF + L-SIG
LEGACY_SYMBOL = 4.0
ACK_RATE = 24e6          # bit/s

MAC_HEADER_BYTES = 36    # QoS data header 26 + FCS 4 + delimiter/padding ~6
SERVICE_BITS = 16
TAIL_BITS = 6


def data_duration(payload_bytes: int, rate: float = HE_MCS9_RATE) -> float:
    """Airtime of one data PPDU carrying `payload_bytes` of MSDU."""
    bits = SERVICE_BITS + 8 * (MAC_HEADER_BYTES + payload_bytes) + TAIL_BITS
    bits_per_symbol = rate * HE_SYMBOL * 1e-6
    n_sym = math.ceil(bits / bits_per_symbol)
    return HE_PREAMBLE + n_sym * HE_SYMBOL


def ack_duration() -> float:
    """Airtime of a 14-byte ACK at the 24 Mbps legacy rate."""
    bits = SERVICE_BITS + 8 * 14 + TAIL_BITS
    n_sym = math.ceil(bits / (ACK_RATE * LEGACY_SYMBOL * 1e-6))
    return LEGACY_PREAMBLE + n_sym * LEGACY_SYMBOL


class Timing:
    """Pre-computed durations for one payload size."""

    def __init__(self, payload_bytes: int = 1500):
        self.payload_bytes = payload_bytes
        self.data = data_duration(payload_bytes)
        self.ack = ack_duration()
        # Medium busy time + the DIFS that follows, as seen by every station.
        self.t_success = self.data + SIFS + self.ack + DIFS
        # After a collision no ACK comes back; stations wait an ACK timeout
        # (SIFS + ACK + one slot) before resuming, then DIFS.
        self.t_collision = self.data + SIFS + self.ack + SLOT + DIFS

    def __repr__(self):
        return (f"Timing(data={self.data:.1f}us, ack={self.ack:.1f}us, "
                f"Ts={self.t_success:.1f}us, Tc={self.t_collision:.1f}us)")
