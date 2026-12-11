"""Generic-slot DCF contention engine.

Instead of stepping every 9 us slot, each iteration jumps straight to the
next event: the smallest remaining backoff among stations with a packet
(Bianchi's "generic slot"), or a packet arrival at an idle station, whichever
comes first. Then it resolves one success or one collision.

All stations hear each other (single BSS, no hidden nodes) and the channel is
error-free, so every failed transmission is a collision.
"""
import math

from .phy import SLOT, SIFS, Timing


class Engine:
    def __init__(self, stations, timing: Timing | None = None):
        self.stations = list(stations)
        self.timing = timing or Timing()
        self.now = 0.0
        self.n_success = 0
        self.n_collision_events = 0

    def run_until(self, t_stop: float) -> None:
        st = self.stations
        T = self.timing
        t_ack_done = T.data + SIFS + T.ack     # data start -> ACK received
        while self.now < t_stop:
            now = self.now
            for s in st:
                s.deliver_arrivals(now)
            active = [s for s in st if s.queue]
            next_arr = min((s.pending_arrival() for s in st if not s.queue),
                           default=math.inf)
            if not active:
                if next_arr == math.inf or next_arr >= t_stop:
                    self.now = t_stop
                    return
                self.now = next_arr
                continue

            k = min(s.backoff for s in active)
            t_fire = now + k * SLOT
            if next_arr < t_fire:
                # An idle station gets a packet mid-countdown: advance only
                # to the slot boundary after it arrives, then re-evaluate.
                j = max(1, math.ceil((next_arr - now) / SLOT))
                for s in active:
                    s.backoff -= j
                self.now = now + j * SLOT
                continue

            for s in active:
                s.backoff -= k
            tx = [s for s in active if s.backoff == 0]
            if len(tx) == 1:
                tx[0].on_success(t_fire + t_ack_done)
                self.n_success += 1
                self.now = t_fire + T.t_success
            else:
                for s in tx:
                    s.on_collision(t_fire + T.t_collision)
                self.n_collision_events += 1
                self.now = t_fire + T.t_collision
