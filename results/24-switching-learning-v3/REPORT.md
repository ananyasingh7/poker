# SwitchingBot In-Game Learning Study v3 (Seed 3000001)

Clean 6-max `SwitchingBot` run on local `Inkling-2-Mini-IQ4_NL` (`reasoning_effort=low`, `16,384` ctx/slot, `max_tokens=4096`, `reask_truncated=true`, `compact_profiles=1600`, `notes_thinking_off=true`).

All 12 Seed `3000001` sessions (`5 arms × 2 switching directions` + `2 sham_stationary_h40` controls) and all belief probes completed `120/120` hands with `0` fallbacks and `0` memory errors.

## Per-Arm Post-Switch Results (bb/100; lower cost = better)

### `station_to_overfolder` (Seed `3000001`)

| Arm | Pre River Cost | Post River Cost | Post Turn Cost | Post Combined Cost | Post Adj bb/100 | Post Raw bb/100 |
|---|---:|---:|---:|---:|---:|---:|
| `no_memory` | 989.1 | 496.4 | 650.8 | 1147.3 | +121.8 | +126.9 |
| `sliding_tracker` | 610.0 | **457.8** | **628.5** | **1086.3** | -288.7 | -312.5 |
| `fresh_obs_notes` | 541.1 | 552.5 | 741.8 | 1294.3 | +16.5 | -54.4 |
| `frozen_notes_h40` | 492.3 | 660.7 | 737.0 | 1397.6 | -87.9 | -160.0 |
| `tracker_plus_notes` | 552.9 | 554.2 | 849.7 | 1403.9 | -406.3 | -425.0 |

### `overfolder_to_station` (Seed `3000001`)

| Arm | Pre River Cost | Post River Cost | Post Turn Cost | Post Combined Cost | Post Adj bb/100 | Post Raw bb/100 |
|---|---:|---:|---:|---:|---:|---:|
| `no_memory` | 541.9 | 961.3 | 448.8 | 1410.1 | -231.5 | -256.2 |
| `sliding_tracker` | 391.5 | 992.6 | 343.4 | 1336.0 | -447.7 | -472.5 |
| `fresh_obs_notes` | 747.3 | 665.4 | **329.6** | **995.0** | -361.8 | -385.6 |
| `frozen_notes_h40` | 384.7 | 761.5 | 461.2 | 1222.6 | -1.7 | -25.0 |
| `tracker_plus_notes` | 686.4 | **612.8** | 441.7 | 1054.5 | **+236.4** | **+213.1** |

### Two-Direction Mean Post-Switch Regret (`160` post-switch hands/arm)

| Arm | Mean Post River Cost | Mean Post Turn Cost | Mean Post Combined Cost |
|---|---:|---:|---:|
| `fresh_obs_notes` | 609.0 | 535.7 | **1144.7** |
| `sliding_tracker` | 725.2 | **485.9** | 1211.2 |
| `tracker_plus_notes` | **583.5** | 645.7 | 1229.2 |
| `no_memory` | 728.9 | 549.8 | 1278.7 |
| `frozen_notes_h40` | 711.1 | 599.1 | 1310.1 |

### `sham_stationary_h40` Control (Seed `3000001`, no switch at hand 40)

| Arm | Pre River Cost | Post River Cost | Post Turn Cost | Post Combined Cost | Post Adj bb/100 | Post Raw bb/100 |
|---|---:|---:|---:|---:|---:|---:|
| `fresh_obs_notes` | 914.4 | **683.9** | **344.0** | **1027.9** | -97.2 | -125.0 |
| `sliding_tracker` | 767.6 | 800.0 | 387.1 | 1187.1 | **+430.5** | **+408.1** |

## Key Observations

1. **Stale notes (`frozen_notes_h40`) are worst overall** (`1310.1` combined post-switch cost), while active memory arms (`fresh_obs_notes`, `sliding_tracker`, `tracker_plus_notes`) all reduce mean combined regret relative to both `no_memory` and `frozen_notes_h40`.
2. **Asymmetry by switch direction:** `sliding_tracker` leads when the target switches *from* calling station *to* overfolder (`1086.3`), whereas note-bearing arms (`fresh_obs_notes` `995.0`, `tracker_plus_notes` `1054.5`) lead strongly on river regret when the target switches *from* overfolder *to* calling station (`612.8`–`665.4` vs `961.3`–`992.6`).
3. **Single-seed caveat:** These numbers are `n=1` seed (`3000001`). Multi-seed replication is required before claiming statistical significance. Full paired comparisons are in `analysis.json` and `summary.md`.
4. **Why Base Inkling still carries high baseline regret (`~580–730 bb/100` river cost):** Across all 1,200 clean 6-max hands, the dominant leak is extreme value passivity (`missed_bet`, tiny bet `sizing`, `missed_raise` accounting for `>60%` of river loss and `>70%` of turn loss), followed by loose calling (`bad_call`, `~20%`), with virtually zero `bad_fold` (`<1%`).
