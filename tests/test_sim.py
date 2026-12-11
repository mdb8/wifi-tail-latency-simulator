import numpy as np
import pytest

from sim.engine import Engine
from sim.metrics import run_summary
from sim.phy import Timing, SLOT
from sim.scenario import Scenario, build_stations
from sim.station import BEBStation, LearningStation, cw_from_action, beb_reference_cw, CW_MIN, CW_MAX
from sim.traffic import BE, ts
from analysis.bianchi import solve, throughput_mbps


def test_timing_is_sane():
    T = Timing(1500)
    assert 100 < T.data < 200          # 1500 B at ~115 Mbps plus preamble
    assert T.t_collision > T.t_success > T.data


def test_cw_mapping():
    assert [cw_from_action(b) for b in range(7)] == [15, 31, 63, 127, 255, 511, 1023]
    assert [beb_reference_cw(r) for r in range(8)] == [15, 31, 63, 127, 255, 511, 1023, 1023]


def test_beb_doubles_and_resets():
    s = BEBStation(0, BE, np.random.default_rng(0))
    s.deliver_arrivals(0.0)
    for expected in [31, 63, 127, 255, 511, 1023, 1023]:
        s.on_collision(1.0)
        assert s.cw == expected
    s.on_success(2.0)
    assert s.cw == CW_MIN and s.retries == 0


def test_retry_limit_drops_packet():
    s = BEBStation(0, BE, np.random.default_rng(0))
    s.deliver_arrivals(0.0)
    for _ in range(8):
        s.on_collision(1.0)
    assert len(s.drop_t) == 1 and s.retries == 0


def test_learning_station_keeps_its_cw():
    s = LearningStation(0, BE, np.random.default_rng(0))
    s.deliver_arrivals(0.0)
    s.set_action(1)
    s.on_collision(1.0)
    s.on_collision(2.0)
    assert s.current_cw() == 31


def test_single_station_never_collides():
    st = build_stations(Scenario(n_stations=1), seed=0)
    Engine(st).run_until(2e6)
    out = run_summary(st, 0, 2e6, 1500)
    assert out["all.collision_rate"] == 0
    # mean delay = DIFS + mean backoff (7.5 slots) + data + SIFS + ACK
    T = Timing()
    expected_ms = (34 + 7.5 * SLOT + T.data + 16 + T.ack) / 1000
    assert out["all.delay_mean_ms"] == pytest.approx(expected_ms, rel=0.05)


def test_beb_backoff_ratio_is_half():
    st = build_stations(Scenario(n_stations=10), seed=1)
    Engine(st).run_until(10e6)
    assert run_summary(st, 1e6, 10e6, 1500)["all.backoff_ratio"] == pytest.approx(0.5, abs=0.02)


@pytest.mark.parametrize("n", [5, 10])
def test_matches_bianchi(n):
    st = build_stations(Scenario(n_stations=n), seed=2)
    Engine(st).run_until(20e6)
    out = run_summary(st, 2e6, 20e6, 1500)
    _, p = solve(n)
    assert out["all.collision_rate"] == pytest.approx(p, rel=0.08)
    assert out["all.thp_total_mbps"] == pytest.approx(throughput_mbps(n), rel=0.05)


def test_ts_traffic_rate():
    sc = Scenario(n_stations=2, traffic="mixed")   # station 0 TS, station 1 BE
    st = build_stations(sc, seed=0)
    Engine(st).run_until(10e6)
    ts_sta = [s for s in st if s.traffic.is_ts][0]
    assert len(ts_sta.done_t) == pytest.approx(1000, abs=2)   # 10 s / 10 ms
