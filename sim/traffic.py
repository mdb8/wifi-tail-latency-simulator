"""Traffic sources.

BE  (best effort): saturated. A new packet becomes head-of-line the moment
    the previous one finishes, so the queue is never empty.
TS  (time sensitive): one packet every `period` us with a `deadline` in us,
    starting at a random phase so stations are not synchronised.
"""
from dataclasses import dataclass


@dataclass
class TrafficSpec:
    kind: str = "BE"             # "BE" or "TS"
    period: float = 10000.0      # us, TS only
    deadline: float = 10000.0    # us, TS only
    queue_limit: int = 200       # packets; overflow counts as a drop

    @property
    def is_ts(self) -> bool:
        return self.kind == "TS"


BE = TrafficSpec("BE")


def ts(period_ms: float = 10.0, deadline_ms: float = 10.0) -> TrafficSpec:
    return TrafficSpec("TS", period=period_ms * 1000.0, deadline=deadline_ms * 1000.0)
