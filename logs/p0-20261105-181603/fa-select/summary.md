# llama.cpp / ggml-hexagon build-and-test results

- device: `1b531bdd`
- repo HEAD: `18bf8c3b2` (`ebateni/decode-split`)
- device binaries: `6e3b963e9 (ebateni/decode-split) built 2026-11-05T12:32:43-05:00`
- date: 2026-11-06T02:59:28-05:00
- reps: 5, ctx: 4096, pp-depth: 0, tg-depth: 1024
- split mode(s): row (1-core rows always run as "single" — nothing to split)
- A/B variable: `GGML_HEXAGON_FA_SELECT` = 2,1

## Results

| model | cores | split | GGML_HEXAGON_FA_SELECT | ubatch | pp_tok | depth | PP t/s | PP x1c | TG t/s | TG x1c | IQ | needle | cookie | PPL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-3.2-3b-instruct-q4_0 | 1 | single | 2 | 1024 | 1024 | 0 | 1813.46 | 1.00x | 24.45 | 1.00x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 1 | single | 1 | 1024 | 1024 | 0 | 284.65 | 1.00x | 25.27 | 1.00x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 1 | single | 2 | 1024 | 1024 | 15360 | 515.80 | 1.00x | 11.56 | 1.00x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 1 | single | 1 | 1024 | 1024 | 15360 | 12.07 | 1.00x | 11.36 | 1.00x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 3 | row | 2 | 1024 | 1024 | 0 | 4277.42 | 2.36x | 48.02 | 1.96x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 3 | row | 1 | 1024 | 1024 | 0 | 743.27 | 2.61x | 48.18 | 1.91x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 3 | row | 2 | 1024 | 1024 | 15360 | 1140.66 | 2.21x | 18.70 | 1.62x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 3 | row | 1 | 1024 | 1024 | 15360 | 29.54 | 2.45x | 18.68 | 1.64x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 4 | row | 2 | 1024 | 1024 | 0 | 5388.11 | 2.97x | 50.95 | 2.08x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 4 | row | 1 | 1024 | 1024 | 0 | 949.71 | 3.34x | 52.60 | 2.08x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 4 | row | 2 | 1024 | 1024 | 15360 | 1844.99 | 3.58x | 23.29 | 2.01x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 4 | row | 1 | 1024 | 1024 | 15360 | 36.79 | 3.05x | 23.26 | 2.05x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 1 | single | 2 | 1024 | 1024 | 0 | 1320.87 | 1.00x | 17.54 | 1.00x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 1 | single | 1 | 1024 | 1024 | 0 | 170.38 | 1.00x | 18.73 | 1.00x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 1 | single | 2 | 1024 | 1024 | 15360 | 353.38 | 1.00x | 7.03 | 1.00x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 1 | single | 1 | 1024 | 1024 | 15360 | 7.04 | 1.00x | 7.51 | 1.00x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | row | 2 | 1024 | 1024 | 0 | 3158.73 | 2.39x | 28.80 | 1.64x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | row | 1 | 1024 | 1024 | 0 | 427.11 | 2.51x | 35.19 | 1.88x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | row | 2 | 1024 | 1024 | 15360 | 899.51 | 2.55x | 8.33 | 1.18x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | row | 1 | 1024 | 1024 | 15360 | 17.19 | 2.44x | 14.04 | 1.87x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | row | 2 | 1024 | 1024 | 0 | 3808.10 | 2.88x | 37.67 | 2.15x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | row | 1 | 1024 | 1024 | 0 | 601.99 | 3.53x | 37.82 | 2.02x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | row | 2 | 1024 | 1024 | 15360 | 1204.78 | 3.41x | 15.23 | 2.17x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | row | 1 | 1024 | 1024 | 15360 | 21.92 | 3.11x | 14.60 | 1.94x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 1 | single | 2 | 1024 | 1024 | 0 | 1355.15 | 1.00x | 15.09 | 1.00x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 1 | single | 1 | 1024 | 1024 | 0 | 194.26 | 1.00x | 20.11 | 1.00x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 1 | single | 2 | 1024 | 1024 | 15360 | 390.02 | 1.00x | 3.79 | 1.00x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 1 | single | 1 | 1024 | 1024 | 15360 | 7.83 | 1.00x | 5.79 | 1.00x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | row | 2 | 1024 | 1024 | 0 | 3110.00 | 2.29x | 21.02 | 1.39x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | row | 1 | 1024 | 1024 | 0 | 487.75 | 2.51x | 40.13 | 2.00x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | row | 2 | 1024 | 1024 | 15360 | 835.53 | 2.14x | 4.09 | 1.08x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | row | 1 | 1024 | 1024 | 15360 | 19.83 | 2.53x | 12.24 | 2.11x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | row | 2 | 1024 | 1024 | 0 | 4103.27 | 3.03x | 29.40 | 1.95x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | row | 1 | 1024 | 1024 | 0 | 653.12 | 3.36x | 38.67 | 1.92x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | row | 2 | 1024 | 1024 | 15360 | 844.15 | 2.16x | 11.02 | 2.91x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | row | 1 | 1024 | 1024 | 15360 | 9.79 | 1.25x | 7.76 | 1.34x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 1 | single | 2 | 1024 | 1024 | 0 | 2132.44 | 1.00x | 33.61 | 1.00x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 1 | single | 1 | 1024 | 1024 | 0 | 354.81 | 1.00x | 30.99 | 1.00x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 1 | single | 2 | 1024 | 1024 | 15360 | 1535.83 | 1.00x | 28.66 | 1.00x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 1 | single | 1 | 1024 | 1024 | 15360 | 34.27 | 1.00x | 17.18 | 1.00x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 3 | row | 2 | 1024 | 1024 | 0 | 4593.00 | 2.15x | 55.39 | 1.65x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 3 | row | 1 | 1024 | 1024 | 0 | 930.42 | 2.62x | 55.97 | 1.81x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 3 | row | 2 | 1024 | 1024 | 15360 | 3479.61 | 2.27x | 44.10 | 1.54x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 3 | row | 1 | 1024 | 1024 | 15360 | 101.29 | 2.96x | 34.20 | 1.99x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 4 | row | 2 | 1024 | 1024 | 0 | 5344.38 | 2.51x | 58.94 | 1.75x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 4 | row | 1 | 1024 | 1024 | 0 | 1142.03 | 3.22x | 56.44 | 1.82x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 4 | row | 2 | 1024 | 1024 | 15360 | 4152.40 | 2.70x | 45.19 | 1.58x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 4 | row | 1 | 1024 | 1024 | 15360 | 117.22 | 3.42x | 34.87 | 2.03x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 1 | single | 2 | 1024 | 1024 | 0 | 1263.00 | 1.00x | 17.61 | 1.00x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 1 | single | 1 | 1024 | 1024 | 0 | 285.66 | 1.00x | 17.86 | 1.00x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 1 | single | 2 | 1024 | 1024 | 15360 | 1045.40 | 1.00x | 15.51 | 1.00x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 1 | single | 1 | 1024 | 1024 | 15360 | 33.36 | 1.00x | 12.18 | 1.00x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 3 | row | 2 | 1024 | 1024 | 0 | 2901.31 | 2.30x | 33.92 | 1.93x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 3 | row | 1 | 1024 | 1024 | 0 | 754.20 | 2.64x | 33.92 | 1.90x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 3 | row | 2 | 1024 | 1024 | 15360 | 2391.24 | 2.29x | 25.40 | 1.64x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 3 | row | 1 | 1024 | 1024 | 15360 | 97.71 | 2.93x | 24.89 | 2.04x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 4 | row | 2 | 1024 | 1024 | 0 | 3371.38 | 2.67x | 37.76 | 2.14x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 4 | row | 1 | 1024 | 1024 | 0 | 943.35 | 3.30x | 36.10 | 2.02x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 4 | row | 2 | 1024 | 1024 | 15360 | 2844.20 | 2.72x | 30.40 | 1.96x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 4 | row | 1 | 1024 | 1024 | 15360 | 105.61 | 3.17x | 26.04 | 2.14x | - | - | - | - |

## PP delta (GGML_HEXAGON_FA_SELECT=2 -> 1), per model / cores / ubatch (split=row)

If the percentage shrinks as ubatch grows, the change and ubatch are NOT additive.

| model | cores | ubatch | pp_tok | depth | PP GGML_HEXAGON_FA_SELECT=2 | PP GGML_HEXAGON_FA_SELECT=1 | delta |
|---|---|---|---|---|---|---|---|
| gemma-4-E2B_q4_0-it | 1 | 1024 | 1024 | 0 | 2132.4 | 354.8 | -83.4% |
| gemma-4-E2B_q4_0-it | 1 | 1024 | 1024 | 15360 | 1535.8 | 34.3 | -97.8% |
| gemma-4-E2B_q4_0-it | 3 | 1024 | 1024 | 0 | 4593.0 | 930.4 | -79.7% |
| gemma-4-E2B_q4_0-it | 3 | 1024 | 1024 | 15360 | 3479.6 | 101.3 | -97.1% |
| gemma-4-E2B_q4_0-it | 4 | 1024 | 1024 | 0 | 5344.4 | 1142.0 | -78.6% |
| gemma-4-E2B_q4_0-it | 4 | 1024 | 1024 | 15360 | 4152.4 | 117.2 | -97.2% |
| gemma-4-E4B_q4_0-it | 1 | 1024 | 1024 | 0 | 1263.0 | 285.7 | -77.4% |
| gemma-4-E4B_q4_0-it | 1 | 1024 | 1024 | 15360 | 1045.4 | 33.4 | -96.8% |
| gemma-4-E4B_q4_0-it | 3 | 1024 | 1024 | 0 | 2901.3 | 754.2 | -74.0% |
| gemma-4-E4B_q4_0-it | 3 | 1024 | 1024 | 15360 | 2391.2 | 97.7 | -95.9% |
| gemma-4-E4B_q4_0-it | 4 | 1024 | 1024 | 0 | 3371.4 | 943.4 | -72.0% |
| gemma-4-E4B_q4_0-it | 4 | 1024 | 1024 | 15360 | 2844.2 | 105.6 | -96.3% |
| llama-3.2-3b-instruct-q4_0 | 1 | 1024 | 1024 | 0 | 1813.5 | 284.6 | -84.3% |
| llama-3.2-3b-instruct-q4_0 | 1 | 1024 | 1024 | 15360 | 515.8 | 12.1 | -97.7% |
| llama-3.2-3b-instruct-q4_0 | 3 | 1024 | 1024 | 0 | 4277.4 | 743.3 | -82.6% |
| llama-3.2-3b-instruct-q4_0 | 3 | 1024 | 1024 | 15360 | 1140.7 | 29.5 | -97.4% |
| llama-3.2-3b-instruct-q4_0 | 4 | 1024 | 1024 | 0 | 5388.1 | 949.7 | -82.4% |
| llama-3.2-3b-instruct-q4_0 | 4 | 1024 | 1024 | 15360 | 1845.0 | 36.8 | -98.0% |
| Phi-3.5-mini-instruct-Q4_0 | 1 | 1024 | 1024 | 0 | 1355.2 | 194.3 | -85.7% |
| Phi-3.5-mini-instruct-Q4_0 | 1 | 1024 | 1024 | 15360 | 390.0 | 7.8 | -98.0% |
| Phi-3.5-mini-instruct-Q4_0 | 3 | 1024 | 1024 | 0 | 3110.0 | 487.8 | -84.3% |
| Phi-3.5-mini-instruct-Q4_0 | 3 | 1024 | 1024 | 15360 | 835.5 | 19.8 | -97.6% |
| Phi-3.5-mini-instruct-Q4_0 | 4 | 1024 | 1024 | 0 | 4103.3 | 653.1 | -84.1% |
| Phi-3.5-mini-instruct-Q4_0 | 4 | 1024 | 1024 | 15360 | 844.1 | 9.8 | -98.8% |
| Qwen3-4B-Instruct_Q4 | 1 | 1024 | 1024 | 0 | 1320.9 | 170.4 | -87.1% |
| Qwen3-4B-Instruct_Q4 | 1 | 1024 | 1024 | 15360 | 353.4 | 7.0 | -98.0% |
| Qwen3-4B-Instruct_Q4 | 3 | 1024 | 1024 | 0 | 3158.7 | 427.1 | -86.5% |
| Qwen3-4B-Instruct_Q4 | 3 | 1024 | 1024 | 15360 | 899.5 | 17.2 | -98.1% |
| Qwen3-4B-Instruct_Q4 | 4 | 1024 | 1024 | 0 | 3808.1 | 602.0 | -84.2% |
| Qwen3-4B-Instruct_Q4 | 4 | 1024 | 1024 | 15360 | 1204.8 | 21.9 | -98.2% |

## Cross-core scaling (GGML_HEXAGON_FA_SELECT=2=Base vs GGML_HEXAGON_FA_SELECT=1=Opt), per model (split=row)

Uses the largest ubatch tested for each model. "vs 1c" is that series's own
speedup over its 1-core result; PP gain is Opt vs Base at that core count.

### gemma-4-E2B_q4_0-it (ubatch=1024)

| Cores | Base PP | vs 1c | Opt PP | vs 1c | PP gain | Base TG | Opt TG |
|---|---|---|---|---|---|---|---|
| 1 | 1536 | 1.00x | 34 | 1.00x | -97.8% | 28.7 | 17.2 |
| 3 | 3480 | 2.27x | 101 | 2.96x | -97.1% | 44.1 | 34.2 |
| 4 | 4152 | 2.70x | 117 | 3.42x | -97.2% | 45.2 | 34.9 |

### gemma-4-E4B_q4_0-it (ubatch=1024)

| Cores | Base PP | vs 1c | Opt PP | vs 1c | PP gain | Base TG | Opt TG |
|---|---|---|---|---|---|---|---|
| 1 | 1045 | 1.00x | 33 | 1.00x | -96.8% | 15.5 | 12.2 |
| 3 | 2391 | 2.29x | 98 | 2.93x | -95.9% | 25.4 | 24.9 |
| 4 | 2844 | 2.72x | 106 | 3.17x | -96.3% | 30.4 | 26.0 |

### llama-3.2-3b-instruct-q4_0 (ubatch=1024)

| Cores | Base PP | vs 1c | Opt PP | vs 1c | PP gain | Base TG | Opt TG |
|---|---|---|---|---|---|---|---|
| 1 | 516 | 1.00x | 12 | 1.00x | -97.7% | 11.6 | 11.4 |
| 3 | 1141 | 2.21x | 30 | 2.45x | -97.4% | 18.7 | 18.7 |
| 4 | 1845 | 3.58x | 37 | 3.05x | -98.0% | 23.3 | 23.3 |

### Phi-3.5-mini-instruct-Q4_0 (ubatch=1024)

| Cores | Base PP | vs 1c | Opt PP | vs 1c | PP gain | Base TG | Opt TG |
|---|---|---|---|---|---|---|---|
| 1 | 390 | 1.00x | 8 | 1.00x | -98.0% | 3.8 | 5.8 |
| 3 | 836 | 2.14x | 20 | 2.53x | -97.6% | 4.1 | 12.2 |
| 4 | 844 | 2.16x | 10 | 1.25x | -98.8% | 11.0 | 7.8 |

### Qwen3-4B-Instruct_Q4 (ubatch=1024)

| Cores | Base PP | vs 1c | Opt PP | vs 1c | PP gain | Base TG | Opt TG |
|---|---|---|---|---|---|---|---|
| 1 | 353 | 1.00x | 7 | 1.00x | -98.0% | 7.0 | 7.5 |
| 3 | 900 | 2.55x | 17 | 2.44x | -98.1% | 8.3 | 14.0 |
| 4 | 1205 | 3.41x | 22 | 3.11x | -98.2% | 15.2 | 14.6 |

## Quality gate

_Quality checks were skipped for this run (--only-perf) — performance numbers alone do NOT establish correctness._

Raw logs: `/local/mnt2/workspace2/llama.cpp.ebateni/decode-split/logs/p0-20261105-181603/fa-select/logs`  ·  iq transcripts: `/local/mnt2/workspace2/llama.cpp.ebateni/decode-split/logs/p0-20261105-181603/fa-select/logs/iq_*.txt`  ·  cookie texts: `/local/mnt2/workspace2/llama.cpp.ebateni/decode-split/logs/p0-20261105-181603/fa-select/logs/cookie_*.txt`
