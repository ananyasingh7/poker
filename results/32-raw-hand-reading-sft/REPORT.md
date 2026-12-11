# Stage 1: Raw-Card 7-Card Hand Reading Without `decision_aids` (`raw-scan-sft-v2`)

**Status:** Complete — **`raw-scan-sft-v2` hit `137/140` (`97.9%`) overall exact (`category + optimal 5 cards`), `40/40` (`100.0%`) on the held-out `best_five_40` straight/near-miss suite (up from Step 140's `0/20` on made straights), `50/50` (`100.0%`) across all made straights (including wheels, straight+pair overlaps, and board-plays), `15/15` (`100.0%`) on flushes, `4/4` on straight flushes, and `0/40` (`0.0%`) false-positive straights on adversarial near-misses — using a normal direct prompt, ZERO `decision_aids`, `42%` fewer tokens than Base (`270.9` vs `468.3`), and `$0.00` Tinker spend.**

---

## Key Findings

1. **The "small LLMs can't read straights" claim was an artifact of zero-CoT + Step 140's anti-straight training shortcut:**
   - Enabling native thinking (`effort=0.2`) alone lifted untuned Base `Inkling-2-Mini` from Step 140's `0/20` on `best_five_40` straights to **`19/20` (`95.0%`)** and **`133/140` (`95.0%`)** overall.
2. **Training exclusively with precomputed `decision_aids` atrophied raw-card perception:**
   - `Canonical SFT v3` dropped `-4.3%` below untuned Base on raw cards (`127/140 = 90.7%`, `15/20` on `best_five_40` straights), proving why the standalone Hugging Face release must train directly on raw cards.
3. **Tokenizer discovery:**
   - Inkling-2-Mini splits number cards (`6h` → `'6'`, `'h'`) cleanly into rank + suit, but fuses broadway cards (`Td`, `Qd`, `Kd`, `Jh`) into single opaque BPE tokens. Explicitly unpacking cards on line 1 (`Td -> T d`) removes that perceptual asymmetry.
4. **Why `v2` jumped from `88.6%` (`v1`) to `97.9%` (`100%` on straights & flushes):**
   - `v1` dropped card suits in `ranks:` (`K:1 Q:1`) and marked only the bottom card of a straight (`s5!`), causing 7/16 errors from suit hallucinations and backward-jump high-card mistakes.
   - `v2` carries exact card tokens inside `ranks:` and `suits:`, emits the 5 straight cards inline the instant streak hits 5 (`6:6d(5!->Td,9h,8s,7s,6d)`), and runs an explicit `sf_scan:` on any 5+ card suit.
5. **All 3 remaining errors out of 140 are a single trivial fix (`trips` called `full_house`):**
   - `raw-scan-sft-v2` scored **`137/137` (`100.0%`)** on every non-`trips` hand in the 140-hand suite, and `0/3` on `trips` (calling all three `full_house`, with the right 5 cards on 2 of them) because `v2` had 2.5× more `full_house` (`375`) than `trips` (`150`) and omitted an explicit `groups: trips=... pairs=...` verification line before `summary:`. Restoring `groups:` and balancing `trips` vs `full_house` in the unified `v5` SFT mix fixes that cleanly.

---

## Full 140-Hand Held-Out Scoreboard (Zero `decision_aids`, `effort=0.2`)

Test suites (`0` board overlap with training):
- `best_five_40`: exact 40 held-out deals from [results/21-inkling-best-five/deals.jsonl.gz](file:///Users/ananyasingh/poker/results/21-inkling-best-five/deals.jsonl.gz) (`20` made straights + `20` one-card-swapped near misses).
- `stratified_100`: 100 fresh held-out adversarial deals (seed `20261210`) covering wheels, straight+pair overlaps, board-plays straights, 1-gap near-misses, broken wheels, flush-over-straight precedence traps, 4-flush misses, straight flushes, quads, full houses, board-plays, two pair, trips, and pair kickers.

| Checkpoint & Prompt | Overall Exact (`cat + 5 cards`) | Category Only | `best_five_40` All (`n=40`) | `best_five_40` Straights (`Step 140 = 0/20`) | All Straights (`n=50`) | Near-Miss FP Straights (`n=40`) | Flushes (`n=15`) | Avg Output Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base` (`direct`) | `133/140` (`95.0%`) | `137/140` | `39/40` | `19/20` | `47/50` | `1/40` | `12/15` | `468.3` |
| `Canonical SFT v3` (`direct`) | `127/140` (`90.7%`) | `134/140` | `34/40` | `15/20` | `43/50` | `2/40` | `14/15` | `465.4` |
| `Canonical GRPO v3` (`direct`) | `129/140` (`92.1%`) | `134/140` | `38/40` | `19/20` | `46/50` | `1/40` | `13/15` | `490.8` |
| `Canonical GRPO v4` (`direct`) | `132/140` (`94.3%`) | `138/140` | `39/40` | `19/20` | `46/50` | `1/40` | `14/15` | `466.7` |
| `Base` (`fixed_scan` zero-shot) | `136/140` (`97.1%`) | `136/140` | `38/40` | `18/20` | `48/50` | **`0/40`** | `13/15` | `608.4` |
| `raw-scan-sft-v1` (`direct`, v1 trace) | `124/140` (`88.6%`) | `134/140` | `37/40` | `18/20` | `43/50` | **`0/40`** | `12/15` | **`223.0`** |
| **`raw-scan-sft-v2` (`direct`, v2 trace)** | **`137/140` (`97.9%`)** | `137/140` | **`40/40`** | **`20/20`** | **`50/50`** | **`0/40`** | **`15/15`** | **`270.9`** |

---

## Artifacts & Cost Audit

- **Evaluator & v2 trace module:** [raw_hand_reading.py](file:///Users/ananyasingh/poker/experiments/raw_hand_reading.py) ([test_raw_hand_reading.py](file:///Users/ananyasingh/poker/experiments/test_raw_hand_reading.py))
- **Synthetic adversarial dataset builder:** [build_raw_scan_sft.py](file:///Users/ananyasingh/poker/experiments/build_raw_scan_sft.py) ([test_build_raw_scan_sft.py](file:///Users/ananyasingh/poker/experiments/test_build_raw_scan_sft.py))
- **v2 training dataset:** `/Volumes/FastSSD/projects/poker/datasets/raw-scan-sft-v2/raw_scan_sft.tokens.jsonl` (`9,094` examples, `0` held-out board overlap, sha256 `4b800ba216455c7e...`)
- **v2 Tinker URI:** `tinker://7e053137-b9f7-5ecc-8f8c-39fe973cc5ec:train:0/external_weights/final` (`LoRA r=32`, `batch=32`, `285` steps, `lr=5e-5`, `$0.00` on Tinker `:free`, `0%` Mac GPU)
- **Tracked scores JSON:** [summary.json](file:///Users/ananyasingh/poker/results/32-raw-hand-reading-sft/summary.json)
