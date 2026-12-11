# Results summary

Mean ± 95% confidence interval over seeds. Delays in ms, throughput in Mbps. Change vs. S0 = relative change of the mean against all-BEB in the same setup.

## E1 - BEB validation against Bianchi (Fig. 3)

| N | Sim collision | Bianchi | Error | Sim thp | Bianchi thp | Error |
|---|---|---|---|---|---|---|
| 2 | 0.110 ± 0.001 | 0.105 | +5.1% | 41.54 ± 0.03 | 42.35 | -1.9% |
| 4 | 0.228 ± 0.001 | 0.231 | -1.3% | 40.40 ± 0.03 | 41.33 | -2.2% |
| 6 | 0.294 ± 0.001 | 0.303 | -3.1% | 39.15 ± 0.02 | 39.93 | -2.0% |
| 8 | 0.337 ± 0.001 | 0.351 | -4.0% | 38.16 ± 0.03 | 38.79 | -1.6% |
| 10 | 0.369 ± 0.001 | 0.386 | -4.4% | 37.35 ± 0.03 | 37.86 | -1.3% |
| 15 | 0.427 ± 0.001 | 0.446 | -4.4% | 35.72 ± 0.02 | 36.08 | -1.0% |
| 20 | 0.467 ± 0.000 | 0.487 | -4.2% | 34.47 ± 0.02 | 34.74 | -0.8% |

## E2 - drlCW-style reproduction: saturated, all 10 stations learning (Fig. A)

| Scheme | p95 | p95 vs S0 | p99 | Total thp | thp vs S0 | Collision rate |
|---|---|---|---|---|---|---|
| S0 BEB | 9.85 ± 0.07 | +0% | 35.45 ± 0.21 | 37.35 ± 0.03 | +0% | 0.369 ± 0.001 |
| S1 DQN | 10.45 ± 0.03 | +6% | 13.71 ± 0.06 | 27.13 ± 0.04 | -27% | 0.659 ± 0.001 |
| S3 Bandit | 10.39 ± 0.01 | +5% | 13.97 ± 0.04 | 27.43 ± 0.04 | -27% | 0.652 ± 0.001 |
| S4 Bandit+fair (proposed) | 8.95 ± 0.11 | -9% | 15.14 ± 0.51 | 37.66 ± 0.30 | +1% | 0.348 ± 0.014 |

## E3 - Main result: mixed traffic, 5 of 10 stations learning (Fig. 4)

| Scheme | Group | p95 | p95 vs S0 | p99 | p99 vs S0 | p99.9 | TS deadline miss | Thp/station | Backoff ratio |
|---|---|---|---|---|---|---|---|---|---|
| S0 BEB | legacy | 5.03 ± 0.09 | +0% | 15.85 ± 0.51 | +0% | 80.17 ± 9.14 | 0.050 ± 0.002 | 3.94 ± 0.02 | 0.500 ± 0.001 |
| S0 BEB | learning | 5.10 ± 0.13 | +0% | 16.59 ± 1.07 | +0% | 79.24 ± 7.92 | 0.052 ± 0.005 | 3.95 ± 0.02 | 0.499 ± 0.002 |
| S1 DQN | legacy | 11.47 ± 0.51 | +128% | 59.97 ± 6.00 | +278% | 169.05 ± 11.63 | 0.130 ± 0.006 | 2.73 ± 0.01 | 0.501 ± 0.001 |
| S1 DQN | learning | 2.99 ± 0.08 | -41% | 4.65 ± 0.24 | -72% | 7.60 ± 0.90 | 0.002 ± 0.002 | 5.04 ± 0.02 | 0.275 ± 0.015 |
| S2 DQN+fair | legacy | 6.35 ± 0.23 | +26% | 22.81 ± 1.81 | +44% | 102.46 ± 6.37 | 0.069 ± 0.004 | 3.54 ± 0.06 | 0.498 ± 0.001 |
| S2 DQN+fair | learning | 4.23 ± 0.07 | -17% | 6.87 ± 0.05 | -59% | 10.60 ± 0.16 | 0.006 ± 0.000 | 4.33 ± 0.06 | 0.503 ± 0.004 |
| S3 Bandit | legacy | 11.57 ± 0.43 | +130% | 64.01 ± 4.24 | +304% | 175.48 ± 5.92 | 0.131 ± 0.006 | 2.72 ± 0.01 | 0.501 ± 0.002 |
| S3 Bandit | learning | 4.09 ± 0.61 | -20% | 8.72 ± 2.23 | -47% | 17.02 ± 4.80 | 0.056 ± 0.035 | 5.05 ± 0.02 | 0.427 ± 0.066 |
| S4 Bandit+fair (proposed) | legacy | 4.54 ± 0.08 | -10% | 13.97 ± 0.42 | -12% | 78.68 ± 7.22 | 0.048 ± 0.003 | 4.24 ± 0.02 | 0.500 ± 0.001 |
| S4 Bandit+fair (proposed) | learning | 5.48 ± 0.71 | +7% | 11.01 ± 5.07 | -34% | 22.23 ± 15.38 | 0.049 ± 0.039 | 3.67 ± 0.02 | 0.734 ± 0.087 |

Network-wide:

| Scheme | Total thp | Collision rate | Jain's index (BE) |
|---|---|---|---|
| S0 BEB | 39.49 ± 0.03 | 0.273 ± 0.001 | 1.000 ± 0.000 |
| S1 DQN | 38.88 ± 0.05 | 0.313 ± 0.002 | 0.882 ± 0.002 |
| S2 DQN+fair | 39.35 ± 0.03 | 0.285 ± 0.002 | 0.907 ± 0.012 |
| S3 Bandit | 38.85 ± 0.05 | 0.313 ± 0.002 | 0.881 ± 0.003 |
| S4 Bandit+fair (proposed) | 39.56 ± 0.03 | 0.266 ± 0.001 | 0.992 ± 0.001 |

## E4 - Coexistence sweep (Fig. 5)

| ρ | Scheme | Legacy p99 | Learning p99 | Legacy TS miss |
|---|---|---|---|---|
| 0.0 | S0 BEB | 24.74 ± 1.21 | - | 0.082 ± 0.005 |
| 0.0 | S1 DQN | 24.74 ± 1.21 | - | 0.082 ± 0.005 |
| 0.0 | S3 Bandit | 24.74 ± 1.21 | - | 0.082 ± 0.005 |
| 0.0 | S4 Bandit+fair (proposed) | 24.74 ± 1.21 | - | 0.082 ± 0.005 |
| 0.2 | S0 BEB | 25.09 ± 1.35 | 23.43 ± 1.93 | 0.083 ± 0.005 |
| 0.2 | S1 DQN | 41.49 ± 2.62 | 4.66 ± 0.44 | 0.121 ± 0.006 |
| 0.2 | S3 Bandit | 41.27 ± 2.65 | 4.98 ± 0.58 | 0.119 ± 0.006 |
| 0.2 | S4 Bandit+fair (proposed) | 23.81 ± 1.00 | 9.75 ± 1.70 | 0.081 ± 0.004 |
| 0.4 | S0 BEB | 24.84 ± 1.29 | 24.57 ± 1.53 | 0.083 ± 0.005 |
| 0.4 | S1 DQN | 84.88 ± 6.41 | 5.21 ± 0.29 | 0.185 ± 0.009 |
| 0.4 | S3 Bandit | 84.26 ± 3.69 | 7.11 ± 1.81 | 0.187 ± 0.007 |
| 0.4 | S4 Bandit+fair (proposed) | 22.38 ± 0.99 | 9.41 ± 0.89 | 0.078 ± 0.005 |
| 0.6 | S0 BEB | 24.69 ± 1.32 | 24.73 ± 1.44 | 0.082 ± 0.005 |
| 0.6 | S1 DQN | 146.51 ± 16.41 | 6.25 ± 0.47 | 0.276 ± 0.026 |
| 0.6 | S3 Bandit | 170.23 ± 8.21 | 9.02 ± 2.55 | 0.314 ± 0.011 |
| 0.6 | S4 Bandit+fair (proposed) | 21.08 ± 0.72 | 9.98 ± 1.06 | 0.074 ± 0.003 |
| 0.8 | S0 BEB | 23.06 ± 1.80 | 25.18 ± 1.30 | 0.076 ± 0.005 |
| 0.8 | S1 DQN | 232.79 ± 28.74 | 7.65 ± 0.27 | 0.394 ± 0.022 |
| 0.8 | S3 Bandit | 361.54 ± 39.30 | 10.62 ± 3.61 | 0.579 ± 0.022 |
| 0.8 | S4 Bandit+fair (proposed) | 20.27 ± 1.37 | 13.39 ± 6.32 | 0.078 ± 0.006 |
| 1.0 | S0 BEB | - | 24.74 ± 1.21 | - |
| 1.0 | S1 DQN | - | 8.87 ± 0.24 | - |
| 1.0 | S3 Bandit | - | 12.94 ± 1.27 | - |
| 1.0 | S4 Bandit+fair (proposed) | - | 17.41 ± 8.55 | - |

## E5 - Fairness target sweep for the proposed scheme (Fig. 6)

| Scheme | Backoff ratio | Learning p95 | Learning p99 | Legacy p95 | Legacy p99 |
|---|---|---|---|---|---|
| S4 Bandit+fair (proposed) | 0.734 ± 0.087 | +7% | -34% | -10% | -12% |
| S4, target 0.6 | 0.818 ± 0.087 | +12% | -36% | -18% | -26% |
| S4, target 0.7 | 0.942 ± 0.062 | +23% | -30% | -23% | -33% |

## E6 - Load change: 4 legacy stations join at t = 30 s (Fig. 7)

Mean of the per-interval 95th-percentile delay, before the join and from 5 s after it.

| Scheme | Legacy before | Legacy after | Learning before | Learning after |
|---|---|---|---|---|
| S0 BEB | 2.88 | 5.11 | 1.64 | 5.22 |
| S2 DQN+fair | 4.08 | 4.01 | 1.84 | 4.48 |
| S4 Bandit+fair (proposed) | 3.01 | 4.95 | 1.72 | 5.85 |

## E7 - Cost (Table 3)

| Scheme | Parameters | Decision time (µs/station) | Training needed | Training time (s) | Bytes exchanged between stations |
|---|---|---|---|---|---|
| S1 DQN | 9159 | 58 | yes | 67 | 0 |
| S2 DQN+fair | 9159 | 61 | yes | 63 | 0 |
| S3 Bandit | 22 | 11 | no | 0 | 0 |
| S4 Bandit+fair (proposed) | 22 | 17 | no | 0 | 0 |

## Hypotheses

- **H1** (unconstrained agents harm legacy stations): S1 changes learning p95 by -41% and legacy p95 by +128%; backoff ratio 0.28 (BEB = 0.50). S3 (unconstrained bandit): learning -20%, legacy +130%.
- **H2** (constrained bandit stays fair and still helps): S4 backoff ratio 0.73; learning p95 +7%, learning p99 -34%; legacy p95 -10%, legacy p99 -12%.
- **H3** (bandit vs. DQN with the same fairness term): learning p95 S4 +7% vs. S2 -17%; learning p99 S4 -34% vs. S2 -59%; legacy p99 S4 -12% vs. S2 +44%. Cost: see E7.
