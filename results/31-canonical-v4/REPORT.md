# Canonical v4: Mixed-Reward PokerBench + 6-Max `GRPO v4`

**Status:** Complete — **`GRPO v4` is our first RL model to beat Base `Inkling-2-Mini` on BOTH held-out PokerBench `n=120` (`45.8%` vs `44.2%`) AND held-out 3-seed (`120`-hand) 6-max (`-26.2%` EV cost, `+143.1 bb/100` luck-adjusted, including a `+155.0 bb/100` winning session on Seed `9100001`), at `$0.000000` Tinker spend.**

---

## Executive Summary

Canonical v3 (`SFT v3` + `GRPO v3`) established a clear Pareto frontier:
- **`SFT v3`** (`Qwen3-32B` solver-verified distillation) led static GTO PokerBench (`46.7%` `n=120` / `60.0%` `first40` exact) while cutting 6-max EV cost by `-34.9%`.
- **`GRPO v3`** (6-max RL from `SFT v3`) slashed 6-max EV cost by `-55.8%` (`789.72 bb/100`) and lifted luck-adjusted return by `+257.7 bb/100` (`-64.58 bb/100`), but gave back `-6.7%` on static PokerBench (`40.0%`).

In **Canonical v4 (`runs/canonical-grpo-v4`)**, we directly attacked that trade-off by mixing **`2` verifiable PokerBench GTO spots × `4` group rollouts (`8` GTO rollouts)** into every 6-max GRPO step alongside `--target-max-tokens 2048` conciseness shaping (`24` iterations from `SFT v3`, `kl=0.08`, `lr=5e-6`, `--graded-only`, `$0.00` on Tinker `:free`).

---

## Full 5-Model Held-Out Leaderboard (`Seeds 9100001..9100003`, `120` Paired Hands + 0-Error `PB120`, `effort=0.2`)

| Model | River EV Cost (bb/100) ↓ | Turn EV Cost (bb/100) ↓ | **Combined EV Cost (bb/100) ↓** | **Luck-Adj Return (bb/100) ↑** | Valid CoT ↑ | PB `n=120` Exact ↑ | PB `first40` Exact ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Base` (`Inkling-2-Mini`)** | `1241.19` | `543.68` | `1784.86` | `-322.23` | `95.2%` (`19/398` inv) | `44.2%` | `52.5%` |
| **`GRPO v2` (from Base, 30 steps)** | `1294.61` | `526.81` | `1821.42` | `-229.31` | `94.8%` (`20/388` inv) | `38.3%` | `52.5%` |
| **`SFT v3` (`Qwen3-32B` distilled)** | `770.53` (`-37.9%`) | `390.78` (`-28.1%`) | `1161.32` (`-34.9%`) | `-131.25` (`+191.0`) | `73.3%` (`85/318` inv) | **`46.7%`** | **`60.0%`** |
| **`GRPO v3` (from `SFT v3`, 6-max)** | **`413.59`** (**`-66.7%`**) | `376.13` (`-30.8%`) | **`789.72`** (**`-55.8%`**) | **`-64.58`** (**`+257.7`**) | `82.0%` (`54/300` inv) | `40.0%` | `50.0%` |
| **`GRPO v4` (from `SFT v3`, mixed PB+6max)** | `954.76` (`-23.1%`) | **`363.24`** (**`-33.2%`**) | `1318.00` (`-26.2%`) | `-179.17` (`+143.1`) | `76.0%` (`81/338` inv) | **`45.8%`** (`+1.6%` vs Base) | `52.5%` |

### Per-Seed 6-Max Breakdown (`GRPO v4` vs `Base`, `40` hands/seed × `3` seeds)

| Seed | `Base` Cost / Adj | **`GRPO v4` Cost / Adj** | Delta (Cost / Adj) |
|---|---:|---:|---:|
| **`9100001`** | `1326.29` / `-157.50` | **`1236.43` / `+155.00`** | `-89.9` / **`+312.5`** |
| **`9100002`** | `1614.65` / `-271.68` | **`1135.74` / `-165.00`** | `-478.9` / `+106.7` |
| **`9100003`** | `2413.64` / `-537.50` | **`1581.82` / `-527.50`** | `-831.8` / `+10.0` |
| **3-Seed Mean** | `1784.86` / `-322.23` | **`1318.00` / `-179.17`** | **`-466.9` / `+143.1`** |

---

## Key Takeaways & Model Selection

1. **Mixed-reward RL solved the static-GTO regression:** `GRPO v4` recovered `+5.8%` PokerBench `n=120` exact match over `GRPO v3` (`45.8%` vs `40.0%`), beating Base (`44.2%`) and setting a new high on river exact (`46.7%`) and 6-max Turn EV cost (`363.24 bb/100`), while sweeping 3/3 seeds vs Base.
2. **Clear champion roles across our 3 winning checkpoints:**
   - **Live 6-Max Play Champion (`canonical-grpo-v3.gguf`):** `789.72 bb/100` combined EV cost (`-55.8%` vs Base), `-64.58 bb/100` luck-adjusted (`+257.7` vs Base), `82.0%` valid CoT.
   - **Static GTO + All-Around Champion (`canonical-sft-v3.gguf`):** `46.7%` PB120 / `60.0%` PB40 exact, `1161.32 bb/100` 6-max EV cost, `-131.25 bb/100` luck-adjusted.
   - **Balanced Mixed-RL Champion (`canonical-grpo-v4.gguf`):** First RL checkpoint beating Base on both PB120 (`45.8%`) and 3/3 6-max seeds (`1318.00 bb/100`, `+155.0 bb/100` winning session on `9100001`).

---

## Artifacts & Cost Audit

- **`GRPO v4` Tinker URI:** `tinker://c82dd024-c5a0-53ab-9988-692e0c85ebde:train:0/external_weights/grpo-000024`
- **`GRPO v4` GGUF Adapter:** `runs/canonical-grpo-v4/canonical-grpo-v4.gguf` (`1.2 GB`)
- **Eval JSONs:** [pokerbench_summary.json](file:///Users/ananyasingh/poker/results/31-canonical-v4/eval-grpo-v4/pokerbench_summary.json), [lab6max_summary.json](file:///Users/ananyasingh/poker/results/31-canonical-v4/eval-grpo-v4/lab6max_summary.json)
- **Tinker 10-day billing (`AdminClient.get_billing_usage`):** **`$0.000000`** (`0` billable records).
- **Colab Pro:** `279.28` CU remaining, `0` active assignments.
- **Local Mac GPU load:** `0%`.
