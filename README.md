# Fair, lightweight learning-based channel access for tail latency in Wi-Fi 8

Simulator and experiments for the wireless & ad hoc networking self-project.
A single Wi-Fi network (one AP, N uplink stations) where some stations run a
learned contention-window (CW) policy and the rest run standard binary
exponential backoff (BEB). The question: do learning stations cut their own
tail latency by taking the channel from legacy stations, and can a lightweight
fairness-constrained bandit avoid that?

Builds on:
- **drlCW**: Yan et al., "Deep Reinforcement Learning based Contention Window Optimization for IEEE 802.11bn," IEEE VTC2024-Spring.
- **FC-MAPPO**: Pan et al., "AI-Enhanced Distributed Channel Access for Collision Avoidance in Future Wi-Fi 8," IEEE GLOBECOM 2025.

---

## 1. Setup (Windows, Git Bash)

```bash
python -m venv .venv
source .venv/Scripts/activate          # macOS/Linux: source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Python 3.10 or newer. Always run commands using `python -m ...` so imports resolve.

## 2. Check the simulator

```bash
python -m pytest
```

10 tests: frame timing, BEB doubling and reset, retry limit, learning stations
keeping their CW, single-station delay, backoff ratio = 0.5 under BEB, TS
packet rate, and simulated collision probability and throughput against
Bianchi's model.

## 3. Run everything

```bash
python -m experiments.run all --quick    # smoke test: 3 seeds, 20 s runs, ~3 min
python -m experiments.run all            # paper results: 10 seeds, 60 s runs
```

The full run took about 20 minutes on a 2-core machine; it scales with cores
(`--workers N` sets how many runs go in parallel, default = cores - 1).
Results go to `results/`, trained DQN models to `models/`.

You can also run steps one at a time, in this order (E2, E3, E4 and E6 need the
trained models; E7 needs E3; `report` reads whatever CSVs exist):

```bash
python -m experiments.run e1
python -m experiments.run train
python -m experiments.run e2 e3 e4 e5 e6 e7 e8 e9
python -m experiments.run report
python -m analysis.paper_figures         # figures used in the IEEE paper
```

Optional: `python -m experiments.tune_bandit` reruns the hyperparameter search
for the proposed bandit on held-out seeds 101-104 (about 10 minutes). The test
seeds used in every experiment are 1-10.

## 4. What each step produces and which statistic it gives you

| Step | Setup | Output files | Paper element | Statistics |
|---|---|---|---|---|
| `e1` | All BEB, saturated, N = 2-20 | `e1.csv`, `figures/fig3_e1_validation` | Fig. 3, Sec. V | Collision probability and throughput vs. N, simulation vs. Bianchi, % error |
| `train` | 60 episodes x 30 s per model | `models/S1_sat.pt`, `S1_mixed.pt`, `S2_mixed.pt`, `*_train.json` | Sec. IV, Table 3 | Training curves (reward, backoff ratio, lambda per episode), training time |
| `e2` | Saturated, all 10 stations learning | `e2.csv`, `figures/figA_e2_reproduction` | Sec. VI-A (drlCW reproduction) | p95/p99 delay, total throughput, collision rate for S0, S1, S3, S4 |
| `e3` | **Main result**: mixed traffic, 5 of 10 learning | `e3.csv`, `e3_cdf.csv`, `figures/fig4_e3_delay_ccdf` | Fig. 4, Sec. VI-B | Legacy vs. learning p95/p99/p99.9 delay, TS deadline-miss rate, throughput per station, backoff ratio, Jain's index |
| `e4` | Mixed, 0-10 learning stations | `e4.csv`, `figures/fig5_e4_coexistence` | Fig. 5 | Legacy and learning p99 delay and legacy TS miss rate vs. fraction ρ |
| `e5` | E3 setup, proposed scheme with targets 0.6, 0.7 | `e5.csv`, `figures/fig6_e5_fairness` | Fig. 6 | Backoff ratio per scheme; learning gain vs. legacy harm |
| `e6` | 4 legacy stations join halfway | `e6_timeseries.csv`, `figures/fig7_e6_load_change` | Fig. 7 | p95 delay per 500 ms interval, before/after the join |
| `e7` | From E3 runs + training logs | `e7.csv` | Table 3 | Parameters, decision time per station, training time, bytes exchanged |
| `e8` | Saturated, N = 2-10, all / half / one station learning (S4) + all-BEB baseline | `e8.csv` | Paper Figs. 4, 5a | p95/p99 change and legacy collision rate vs. N, on the anchor papers' own axes |
| `e9` | E3 setup, S0, S2, S4 | `e9_retry_stage.csv`, `e9_actions.csv` | Paper Sec. VII | Backoff ratio split by BEB retry stage; CW choice frequencies |
| `report` | | `summary.md`, all figures | All | Every table above as mean ± 95% CI, change vs. S0, and a hypothesis check (H1-H3) |

`analysis/paper_figures.py` draws the paper's Figs. 3-7 into
`results/paper_figs/` from the CSVs and from `analysis/anchor_values.csv`
(values taken from the drlCW and FC-MAPPO papers; FC-MAPPO's are read off its
Fig. 6 by eye).

`results/summary.md` is the file to copy numbers from. Figures come as PNG
(300 dpi, for slides) and PDF (vector, for the LaTeX paper), sized for one
IEEE column (3.5 in), which keeps each under the 1/6-page limit.

## 5. Schemes

| ID | Scheme | Notes |
|---|---|---|
| S0 | All BEB | Baseline. The would-be learning stations run BEB too |
| S1 | Double DQN, latency reward, no fairness term | drlCW-style; one network shared by all learning stations |
| S2 | Double DQN + fairness penalty | Same as S1 with the Lagrangian fairness term |
| S3 | Discounted-UCB bandit, no fairness term | Ablation |
| S4 | Discounted-UCB bandit + fairness constraint | **Proposed** |

Every learning station picks b in {0..6} every 500 ms and uses CW = 2^(4+b) - 1
(15 ... 1023), fixed for that interval (no doubling).

## 6. Model details to state in the paper

**PHY/MAC** (`sim/phy.py`, `sim/station.py`): 802.11ax, 20 MHz, 1 spatial
stream, HE-MCS9 (114.7 Mbps), 1500-byte payload, data frame 152.8 µs, ACK
28 µs at 24 Mbps. Slot 9 µs, SIFS 16 µs, DIFS 34 µs. CWmin 15, CWmax 1023,
retry limit 7. No RTS/CTS, no aggregation, error-free channel, all stations
hear each other (as in FC-MAPPO).

**Traffic** (`sim/traffic.py`): BE = saturated. TS = one 1500-byte packet every
10 ms with a 10 ms deadline. In "mixed" traffic every second station of each
type is TS. A 2 ms period overloaded the network (100% misses), so 10 ms was
chosen to put BEB at about 5% deadline misses.

**Delay** = time from when a packet enters the queue (TS) or becomes head of
line (BE) until its ACK is received. Dropped TS packets count as deadline
misses.

**Engine** (`sim/engine.py`): jumps from event to event (Bianchi's generic
slot) instead of stepping every 9 µs slot. Validated against Bianchi's model:
throughput within about 2% and collision probability within about 5% (E1). The
small, consistent gap in collision probability is expected: real DCF freezes
backoff during busy periods, while Bianchi's model decrements once per generic
slot.

**Fairness metric** (`sim/station.py`, `sim/metrics.py`): FC-MAPPO's backoff
ratio is B/CW, which is always about 0.5 when the action *is* the CW. This
project uses

    backoff ratio = sum(B) / sum(CW_BEB),   CW_BEB = min(16 * 2^retries, 1024) - 1

i.e. the backoff a station actually drew compared with the CW a BEB station
would use in the same retry state. It is 0.5 for BEB; lower means more
aggressive.

**Reward** (`env/wifi_env.py`): r = thp/thp_ref - d95/d_ref - loss_or_miss -
lambda * max(0, 0.5 - backoff ratio). thp_ref and d_ref come from the station's
own first 500 ms, during which it runs BEB, so no pre-simulated CSMA/CA run is
needed (drlCW needed one).

**Proposed bandit** (`agents/bandit.py`): discounted UCB (gamma 0.98,
c 0.1) over the 7 arms. Past plays are re-scored with the current lambda.
Asymmetric dual update: lambda rises by eta * (0.5 - ratio) when a station is
too aggressive (eta = 5), but falls by at most eta * 0.02 per interval when it
is polite. With a symmetric update, stations met the average constraint by
alternating polite and aggressive intervals while still hurting legacy
stations. That's worth a sentence in the paper. The hyperparameters were
selected on seeds 101-104.

**DQN baselines** (`agents/dqn.py`): Double DQN, MLP 70-64-64-7 over the last
10 observations (replacing drlCW's LSTM), one network shared by all learning
stations, gamma 0.9, lr 5e-4, batch 32, epsilon 1 -> 0.01 (decay 0.99 per
step), soft update tau 0.004 (drlCW Table I). Replay memory 5000 because
experiences from several stations are pooled. Trained online, then tested with
exploration off and the network frozen.

## 7. Code layout

```
sim/        phy.py, traffic.py, station.py, engine.py, metrics.py, scenario.py
agents/     bandit.py (proposed), dqn.py (baselines)
env/        wifi_env.py   Gym-style multi-agent wrapper, one step = 500 ms
analysis/   bianchi.py, plots.py, summary.py
experiments/core.py (run one episode, train DQN), run.py (E1-E9), tune_bandit.py
tests/      test_sim.py
```
