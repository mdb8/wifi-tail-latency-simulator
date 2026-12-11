"""Stations: legacy BEB and learning (agent-controlled CW).

Both classes share exactly the same contention code. The only difference is
what happens to the contention window (CW) after a success or a collision:

* BEBStation:      CW = 15 -> 31 -> ... -> 1023 on collisions, reset on success.
* LearningStation: CW = 2**(4+b) - 1, chosen by an agent every decision
                   interval, kept fixed (no doubling) inside the interval.
                   Before the agent's first decision it behaves like BEB, which
                   gives the station a reference interval for its reward.
"""
from collections import deque

from .traffic import TrafficSpec

CW_MIN = 15
CW_MAX = 1023
RETRY_LIMIT = 7


def cw_from_action(b: int) -> int:
    """Action b in {0..6} -> CW in {15, 31, ..., 1023} (drlCW's 2^(4+b), minus 1)."""
    return (1 << (4 + int(b))) - 1


def beb_reference_cw(retries: int) -> int:
    """CW a legacy BEB station would use after `retries` failed attempts."""
    return min((CW_MIN + 1) << retries, CW_MAX + 1) - 1


class BEBStation:
    kind = "legacy"

    def __init__(self, sid: int, traffic: TrafficSpec, rng, start_time: float = 0.0):
        self.sid = sid
        self.traffic = traffic
        self.rng = rng
        self.start_time = start_time
        self.cw = CW_MIN
        self.retries = 0
        self.backoff = 0
        self.queue = deque()           # arrival times (us) of queued packets
        if traffic.is_ts:
            self.next_arrival = start_time + rng.uniform(0, traffic.period)
        else:
            self.next_arrival = start_time
        # ---- statistics (raw logs; metrics.py summarises them) ----
        self.done_t = []        # completion time of each delivered packet
        self.done_delay = []    # its delay (us)
        self.drop_t = []        # time of each dropped packet
        self.att_t = []         # time of every transmission attempt
        self.att_coll = []      # 1 if that attempt collided, else 0
        self.bo_draw = []       # every backoff value drawn
        self.bo_ref = []        # CW a BEB station would have used for that draw
        self.bo_t = []

    # ------------------------------------------------------------------ traffic
    def deliver_arrivals(self, now: float) -> None:
        """Move packets that have arrived by `now` into the queue."""
        if now < self.start_time:
            return
        was_empty = not self.queue
        if self.traffic.is_ts:
            while self.next_arrival <= now:
                if len(self.queue) < self.traffic.queue_limit:
                    self.queue.append(self.next_arrival)
                else:
                    self.drop_t.append(self.next_arrival)
                self.next_arrival += self.traffic.period
        elif not self.queue:
            self.queue.append(now)        # saturated: HOL time = now
        if was_empty and self.queue:
            self.draw_backoff(now)

    def pending_arrival(self) -> float:
        """Time this idle station will next have a packet (inf if never)."""
        if self.queue:
            return float("inf")
        return max(self.next_arrival, self.start_time)

    # ---------------------------------------------------------------- contention
    def current_cw(self) -> int:
        return self.cw

    def draw_backoff(self, now: float) -> None:
        cw = self.current_cw()
        self.backoff = int(self.rng.integers(0, cw + 1))
        # Fairness metric adapted from FC-MAPPO: log each backoff together with
        # the CW a legacy BEB station would use in the same retry state. The
        # backoff ratio is sum(B) / sum(CW_BEB), which is 0.5 under BEB.
        self.bo_draw.append(self.backoff)
        self.bo_ref.append(beb_reference_cw(self.retries))
        self.bo_t.append(now)

    def on_success(self, t_done: float) -> None:
        self.att_t.append(t_done)
        self.att_coll.append(0)
        arrival = self.queue.popleft()
        self.done_t.append(t_done)
        self.done_delay.append(t_done - arrival)
        self.retries = 0
        self._after_success()
        if not self.traffic.is_ts:
            self.queue.append(t_done)     # next saturated packet becomes HOL
        if self.queue:
            self.draw_backoff(t_done)

    def on_collision(self, t_done: float) -> None:
        self.att_t.append(t_done)
        self.att_coll.append(1)
        self.retries += 1
        if self.retries > RETRY_LIMIT:
            self.queue.popleft()
            self.drop_t.append(t_done)
            self.retries = 0
            self._after_success()         # CW resets after a drop, as in 802.11
            if not self.traffic.is_ts:
                self.queue.append(t_done)
        else:
            self._after_collision()
        if self.queue:
            self.draw_backoff(t_done)

    # BEB behaviour
    def _after_success(self) -> None:
        self.cw = CW_MIN

    def _after_collision(self) -> None:
        self.cw = min(2 * self.cw + 1, CW_MAX)


class LearningStation(BEBStation):
    kind = "learning"

    def __init__(self, sid, traffic, rng, start_time: float = 0.0):
        super().__init__(sid, traffic, rng, start_time)
        self.agent_cw = None      # None = behave as BEB (reference interval)
        self.action = None

    def set_action(self, b: int) -> None:
        self.action = int(b)
        self.agent_cw = cw_from_action(b)

    def current_cw(self) -> int:
        return self.cw if self.agent_cw is None else self.agent_cw

    def _after_success(self) -> None:
        self.cw = CW_MIN

    def _after_collision(self) -> None:
        if self.agent_cw is None:
            self.cw = min(2 * self.cw + 1, CW_MAX)
        # else: keep the agent's CW, no doubling
