"""Turn the stations' raw logs into the statistics the project reports."""
import numpy as np

from .traffic import TrafficSpec


def _window(t, v, t0, t1):
    t = np.asarray(t)
    v = np.asarray(v)
    if t.size == 0:
        return v[:0]
    i0, i1 = np.searchsorted(t, [t0, t1])
    return v[i0:i1]


def station_delays(s, t0, t1):
    """Delays (us) of packets delivered in [t0, t1)."""
    return _window(s.done_t, s.done_delay, t0, t1)


def station_drops(s, t0, t1):
    d = np.asarray(s.drop_t)
    return int(((d >= t0) & (d < t1)).sum()) if d.size else 0


def station_bo_sums(s, t0, t1):
    """(sum of backoffs drawn, sum of BEB reference CWs) in [t0, t1)."""
    return (float(np.sum(_window(s.bo_t, s.bo_draw, t0, t1))),
            float(np.sum(_window(s.bo_t, s.bo_ref, t0, t1))))


def station_bo_ratio(s, t0, t1):
    """Backoff ratio sum(B) / sum(CW_BEB); 0.5 for a BEB station, lower = more aggressive."""
    b, ref = station_bo_sums(s, t0, t1)
    return b / ref if ref > 0 else float("nan")


def jain(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0 or np.all(x == 0):
        return float("nan")
    return float(x.sum() ** 2 / (x.size * (x ** 2).sum()))


def pct(d, q):
    return float(np.percentile(d, q)) if len(d) else float("nan")


def group_summary(stations, t0, t1, payload_bytes):
    """Statistics for a group of stations (e.g. legacy BE) over [t0, t1)."""
    if not stations:
        return {}
    dur_s = (t1 - t0) * 1e-6
    delays, thp, drops, delivered, ratios = [], [], 0, 0, []
    attempts = collisions = 0
    ts_missed = ts_total = 0
    for s in stations:
        d = station_delays(s, t0, t1)
        n_drop = station_drops(s, t0, t1)
        delays.append(d)
        thp.append(len(d) * payload_bytes * 8 / dur_s / 1e6)   # Mbps
        drops += n_drop
        delivered += len(d)
        ratios.append(station_bo_ratio(s, t0, t1))   # one value per station
        c = _window(s.att_t, s.att_coll, t0, t1)
        attempts += len(c)
        collisions += int(np.sum(c))
        if s.traffic.is_ts:
            ts_missed += int((d > s.traffic.deadline).sum()) + n_drop
            ts_total += len(d) + n_drop
    d_all = np.concatenate(delays) / 1000.0 if delays else np.array([])   # ms
    r_all = np.array([r for r in ratios if r == r])
    return {
        "n_stations": len(stations),
        "delay_mean_ms": float(d_all.mean()) if d_all.size else float("nan"),
        "delay_p50_ms": pct(d_all, 50),
        "delay_p95_ms": pct(d_all, 95),
        "delay_p99_ms": pct(d_all, 99),
        "delay_p999_ms": pct(d_all, 99.9),
        "thp_per_sta_mbps": float(np.mean(thp)),
        "thp_total_mbps": float(np.sum(thp)),
        "collision_rate": collisions / attempts if attempts else float("nan"),
        "drop_rate": drops / (delivered + drops) if delivered + drops else 0.0,
        "deadline_miss_rate": ts_missed / ts_total if ts_total else float("nan"),
        "backoff_ratio": float(r_all.mean()) if r_all.size else float("nan"),
        "backoff_ratio_min": float(r_all.min()) if r_all.size else float("nan"),
    }


def run_summary(stations, t0, t1, payload_bytes):
    """Summary split by station type (legacy/learning) and traffic (BE/TS)."""
    out = {}
    groups = {
        "all": stations,
        "legacy": [s for s in stations if s.kind == "legacy"],
        "learning": [s for s in stations if s.kind == "learning"],
    }
    for name, grp in list(groups.items()):
        groups[f"{name}_BE"] = [s for s in grp if not s.traffic.is_ts]
        groups[f"{name}_TS"] = [s for s in grp if s.traffic.is_ts]
    for name, grp in groups.items():
        for k, v in group_summary(grp, t0, t1, payload_bytes).items():
            out[f"{name}.{k}"] = v
    dur_s = (t1 - t0) * 1e-6
    be = [s for s in stations if not s.traffic.is_ts]
    out["jain_BE"] = jain([len(station_delays(s, t0, t1)) for s in be])
    out["jain_all_norm"] = jain([
        len(station_delays(s, t0, t1)) /
        (dur_s * 1e6 / s.traffic.period if s.traffic.is_ts else 1.0)
        for s in stations
    ]) if not be else out["jain_BE"]
    return out


def collect_delays(stations, t0, t1):
    """Per-packet delays (ms) by group, for CDF plots."""
    out = {}
    for kind in ("legacy", "learning"):
        for tr in ("BE", "TS"):
            ds = [station_delays(s, t0, t1) for s in stations
                  if s.kind == kind and (s.traffic.is_ts == (tr == "TS"))]
            out[f"{kind}_{tr}"] = (np.concatenate(ds) / 1000.0) if ds else np.array([])
    return out
