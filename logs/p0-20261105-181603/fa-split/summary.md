# llama.cpp / ggml-hexagon build-and-test results

- device: `1b531bdd`
- repo HEAD: `b060ffc80` (`ebateni/decode-split`)
- device binaries: `6e3b963e9 (ebateni/decode-split) built 2026-11-05T12:32:43-05:00`
- date: 2026-11-06T07:10:05-05:00
- reps: 5, ctx: 4096, pp-depth: 0, tg-depth: 1024
- split mode(s): row (1-core rows always run as "single" — nothing to split)
- A/B variable: `GGML_HEXAGON_FA_SPLIT` = 1,0

## Results

| model | cores | split | GGML_HEXAGON_FA_SPLIT | ubatch | pp_tok | depth | PP t/s | PP x1c | TG t/s | TG x1c | IQ | needle | cookie | PPL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-3.2-3b-instruct-q4_0 | 1 | single | 1 | 1024 | 1024 | 0 | 1813.31 | 1.00x | 24.40 | 1.00x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 1 | single | 0 | 1024 | 1024 | 0 | 1813.75 | 1.00x | 24.40 | 1.00x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 1 | single | 1 | 1024 | 1024 | 15360 | 511.73 | 1.00x | 11.35 | 1.00x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 1 | single | 0 | 1024 | 1024 | 15360 | 511.50 | 1.00x | 11.36 | 1.00x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 3 | row | 1 | 1024 | 1024 | 0 | 4240.63 | 2.34x | 46.21 | 1.89x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 3 | row | 0 | 1024 | 1024 | 0 | 3309.53 | 1.82x | 46.33 | 1.90x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 3 | row | 1 | 1024 | 1024 | 15360 | 1139.42 | 2.23x | 18.07 | 1.59x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 3 | row | 0 | 1024 | 1024 | 15360 | 1147.08 | 2.24x | 18.08 | 1.59x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 4 | row | 1 | 1024 | 1024 | 0 | 5475.38 | 3.02x | 52.18 | 2.14x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 4 | row | 0 | 1024 | 1024 | 0 | 3728.14 | 2.06x | 51.97 | 2.13x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 4 | row | 1 | 1024 | 1024 | 15360 | 1853.12 | 3.62x | 23.24 | 2.05x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 4 | row | 0 | 1024 | 1024 | 15360 | 1549.58 | 3.03x | 22.55 | 1.99x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 1 | single | 1 | 1024 | 1024 | 0 | 1335.40 | 1.00x | 18.34 | 1.00x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 1 | single | 0 | 1024 | 1024 | 0 | 1334.85 | 1.00x | 18.34 | 1.00x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 1 | single | 1 | 1024 | 1024 | 15360 | 355.79 | 1.00x | 7.88 | 1.00x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 1 | single | 0 | 1024 | 1024 | 15360 | 355.92 | 1.00x | 7.87 | 1.00x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | row | 1 | 1024 | 1024 | 0 | 3151.25 | 2.36x | 29.89 | 1.63x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | row | 0 | 1024 | 1024 | 0 | 2442.53 | 1.83x | 28.60 | 1.56x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | row | 1 | 1024 | 1024 | 15360 | 895.99 | 2.52x | 9.42 | 1.20x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | row | 0 | 1024 | 1024 | 15360 | 915.68 | 2.57x | 9.42 | 1.20x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | row | 1 | 1024 | 1024 | 0 | 3737.19 | 2.80x | 37.53 | 2.05x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | row | 0 | 1024 | 1024 | 0 | 2600.64 | 1.95x | 29.93 | 1.63x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | row | 1 | 1024 | 1024 | 15360 | 1264.65 | 3.55x | 21.75 | 2.76x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | row | 0 | 1024 | 1024 | 15360 | 1277.62 | 3.59x | 9.56 | 1.21x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 1 | single | 1 | 1024 | 1024 | 0 | 1325.56 | 1.00x | 13.76 | 1.00x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 1 | single | 0 | 1024 | 1024 | 0 | 1324.87 | 1.00x | 13.76 | 1.00x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 1 | single | 1 | 1024 | 1024 | 15360 | 360.88 | 1.00x | 3.79 | 1.00x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 1 | single | 0 | 1024 | 1024 | 15360 | 390.03 | 1.00x | 3.79 | 1.00x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | row | 1 | 1024 | 1024 | 0 | 3108.66 | 2.35x | 21.01 | 1.53x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | row | 0 | 1024 | 1024 | 0 | 2521.13 | 1.90x | 21.00 | 1.53x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | row | 1 | 1024 | 1024 | 15360 | 836.65 | 2.32x | 4.09 | 1.08x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | row | 0 | 1024 | 1024 | 15360 | 449.42 | 1.15x | 4.09 | 1.08x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | row | 1 | 1024 | 1024 | 0 | 4077.80 | 3.08x | 29.28 | 2.13x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | row | 0 | 1024 | 1024 | 0 | 2701.36 | 2.04x | 19.37 | 1.41x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | row | 1 | 1024 | 1024 | 15360 | 1416.71 | 3.93x | 2.22 | 0.59x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | row | 0 | 1024 | 1024 | 15360 | 416.68 | 1.07x | 2.61 | 0.69x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 1 | single | 1 | 1024 | 1024 | 0 | 2118.31 | 1.00x | 32.51 | 1.00x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 1 | single | 0 | 1024 | 1024 | 0 | 2118.22 | 1.00x | 32.53 | 1.00x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 1 | single | 1 | 1024 | 1024 | 15360 | 1530.97 | 1.00x | 27.61 | 1.00x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 1 | single | 0 | 1024 | 1024 | 15360 | 1532.41 | 1.00x | 27.61 | 1.00x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 3 | row | 1 | 1024 | 1024 | 0 | 4634.16 | 2.19x | 56.68 | 1.74x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 3 | row | 0 | 1024 | 1024 | 0 | 4438.51 | 2.10x | 56.64 | 1.74x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 3 | row | 1 | 1024 | 1024 | 15360 | 3459.48 | 2.26x | 43.72 | 1.58x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 3 | row | 0 | 1024 | 1024 | 15360 | 3398.53 | 2.22x | 43.73 | 1.58x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 4 | row | 1 | 1024 | 1024 | 0 | 5285.21 | 2.50x | 56.88 | 1.75x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 4 | row | 0 | 1024 | 1024 | 0 | 5283.39 | 2.49x | 57.20 | 1.76x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 4 | row | 1 | 1024 | 1024 | 15360 | 4167.75 | 2.72x | 43.33 | 1.57x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 4 | row | 0 | 1024 | 1024 | 15360 | 4168.02 | 2.72x | 44.86 | 1.62x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 1 | single | 1 | 1024 | 1024 | 0 | 1262.17 | 1.00x | 17.61 | 1.00x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 1 | single | 0 | 1024 | 1024 | 0 | 1264.28 | 1.00x | 18.28 | 1.00x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 1 | single | 1 | 1024 | 1024 | 15360 | 1047.18 | 1.00x | 15.51 | 1.00x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 1 | single | 0 | 1024 | 1024 | 15360 | 1041.71 | 1.00x | 15.05 | 1.00x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 3 | row | 1 | 1024 | 1024 | 0 | 2901.18 | 2.30x | 32.66 | 1.85x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 3 | row | 0 | 1024 | 1024 | 0 | 2595.78 | 2.05x | 32.65 | 1.79x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 3 | row | 1 | 1024 | 1024 | 15360 | 2348.00 | 2.24x | 25.36 | 1.64x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 3 | row | 0 | 1024 | 1024 | 15360 | 2179.80 | 2.09x | 25.37 | 1.69x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 4 | row | 1 | 1024 | 1024 | 0 | 3360.81 | 2.66x | 36.39 | 2.07x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 4 | row | 0 | 1024 | 1024 | 0 | 2900.97 | 2.29x | 35.49 | 1.94x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 4 | row | 1 | 1024 | 1024 | 15360 | 2823.73 | 2.70x | 31.48 | 2.03x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 4 | row | 0 | 1024 | 1024 | 15360 | 2498.23 | 2.40x | 26.28 | 1.75x | - | - | - | - |

## PP delta (GGML_HEXAGON_FA_SPLIT=1 -> 0), per model / cores / ubatch (split=row)

If the percentage shrinks as ubatch grows, the change and ubatch are NOT additive.

| model | cores | ubatch | pp_tok | depth | PP GGML_HEXAGON_FA_SPLIT=1 | PP GGML_HEXAGON_FA_SPLIT=0 | delta |
|---|---|---|---|---|---|---|---|
| gemma-4-E2B_q4_0-it | 1 | 1024 | 1024 | 0 | 2118.3 | 2118.2 | -0.0% |
| gemma-4-E2B_q4_0-it | 1 | 1024 | 1024 | 15360 | 1531.0 | 1532.4 | +0.1% |
| gemma-4-E2B_q4_0-it | 3 | 1024 | 1024 | 0 | 4634.2 | 4438.5 | -4.2% |
| gemma-4-E2B_q4_0-it | 3 | 1024 | 1024 | 15360 | 3459.5 | 3398.5 | -1.8% |
| gemma-4-E2B_q4_0-it | 4 | 1024 | 1024 | 0 | 5285.2 | 5283.4 | -0.0% |
| gemma-4-E2B_q4_0-it | 4 | 1024 | 1024 | 15360 | 4167.8 | 4168.0 | +0.0% |
| gemma-4-E4B_q4_0-it | 1 | 1024 | 1024 | 0 | 1262.2 | 1264.3 | +0.2% |
| gemma-4-E4B_q4_0-it | 1 | 1024 | 1024 | 15360 | 1047.2 | 1041.7 | -0.5% |
| gemma-4-E4B_q4_0-it | 3 | 1024 | 1024 | 0 | 2901.2 | 2595.8 | -10.5% |
| gemma-4-E4B_q4_0-it | 3 | 1024 | 1024 | 15360 | 2348.0 | 2179.8 | -7.2% |
| gemma-4-E4B_q4_0-it | 4 | 1024 | 1024 | 0 | 3360.8 | 2901.0 | -13.7% |
| gemma-4-E4B_q4_0-it | 4 | 1024 | 1024 | 15360 | 2823.7 | 2498.2 | -11.5% |
| llama-3.2-3b-instruct-q4_0 | 1 | 1024 | 1024 | 0 | 1813.3 | 1813.8 | +0.0% |
| llama-3.2-3b-instruct-q4_0 | 1 | 1024 | 1024 | 15360 | 511.7 | 511.5 | -0.0% |
| llama-3.2-3b-instruct-q4_0 | 3 | 1024 | 1024 | 0 | 4240.6 | 3309.5 | -22.0% |
| llama-3.2-3b-instruct-q4_0 | 3 | 1024 | 1024 | 15360 | 1139.4 | 1147.1 | +0.7% |
| llama-3.2-3b-instruct-q4_0 | 4 | 1024 | 1024 | 0 | 5475.4 | 3728.1 | -31.9% |
| llama-3.2-3b-instruct-q4_0 | 4 | 1024 | 1024 | 15360 | 1853.1 | 1549.6 | -16.4% |
| Phi-3.5-mini-instruct-Q4_0 | 1 | 1024 | 1024 | 0 | 1325.6 | 1324.9 | -0.1% |
| Phi-3.5-mini-instruct-Q4_0 | 1 | 1024 | 1024 | 15360 | 360.9 | 390.0 | +8.1% |
| Phi-3.5-mini-instruct-Q4_0 | 3 | 1024 | 1024 | 0 | 3108.7 | 2521.1 | -18.9% |
| Phi-3.5-mini-instruct-Q4_0 | 3 | 1024 | 1024 | 15360 | 836.6 | 449.4 | -46.3% |
| Phi-3.5-mini-instruct-Q4_0 | 4 | 1024 | 1024 | 0 | 4077.8 | 2701.4 | -33.8% |
| Phi-3.5-mini-instruct-Q4_0 | 4 | 1024 | 1024 | 15360 | 1416.7 | 416.7 | -70.6% |
| Qwen3-4B-Instruct_Q4 | 1 | 1024 | 1024 | 0 | 1335.4 | 1334.8 | -0.0% |
| Qwen3-4B-Instruct_Q4 | 1 | 1024 | 1024 | 15360 | 355.8 | 355.9 | +0.0% |
| Qwen3-4B-Instruct_Q4 | 3 | 1024 | 1024 | 0 | 3151.2 | 2442.5 | -22.5% |
| Qwen3-4B-Instruct_Q4 | 3 | 1024 | 1024 | 15360 | 896.0 | 915.7 | +2.2% |
| Qwen3-4B-Instruct_Q4 | 4 | 1024 | 1024 | 0 | 3737.2 | 2600.6 | -30.4% |
| Qwen3-4B-Instruct_Q4 | 4 | 1024 | 1024 | 15360 | 1264.7 | 1277.6 | +1.0% |

## Cross-core scaling (GGML_HEXAGON_FA_SPLIT=1=Base vs GGML_HEXAGON_FA_SPLIT=0=Opt), per model (split=row)

Uses the largest ubatch tested for each model. "vs 1c" is that series's own
speedup over its 1-core result; PP gain is Opt vs Base at that core count.

### gemma-4-E2B_q4_0-it (ubatch=1024)

| Cores | Base PP | vs 1c | Opt PP | vs 1c | PP gain | Base TG | Opt TG |
|---|---|---|---|---|---|---|---|
| 1 | 1531 | 1.00x | 1532 | 1.00x | +0.1% | 27.6 | 27.6 |
| 3 | 3459 | 2.26x | 3399 | 2.22x | -1.8% | 43.7 | 43.7 |
| 4 | 4168 | 2.72x | 4168 | 2.72x | +0.0% | 43.3 | 44.9 |

### gemma-4-E4B_q4_0-it (ubatch=1024)

| Cores | Base PP | vs 1c | Opt PP | vs 1c | PP gain | Base TG | Opt TG |
|---|---|---|---|---|---|---|---|
| 1 | 1047 | 1.00x | 1042 | 1.00x | -0.5% | 15.5 | 15.1 |
| 3 | 2348 | 2.24x | 2180 | 2.09x | -7.2% | 25.4 | 25.4 |
| 4 | 2824 | 2.70x | 2498 | 2.40x | -11.5% | 31.5 | 26.3 |

### llama-3.2-3b-instruct-q4_0 (ubatch=1024)

| Cores | Base PP | vs 1c | Opt PP | vs 1c | PP gain | Base TG | Opt TG |
|---|---|---|---|---|---|---|---|
| 1 | 512 | 1.00x | 512 | 1.00x | -0.0% | 11.3 | 11.4 |
| 3 | 1139 | 2.23x | 1147 | 2.24x | +0.7% | 18.1 | 18.1 |
| 4 | 1853 | 3.62x | 1550 | 3.03x | -16.4% | 23.2 | 22.6 |

### Phi-3.5-mini-instruct-Q4_0 (ubatch=1024)

| Cores | Base PP | vs 1c | Opt PP | vs 1c | PP gain | Base TG | Opt TG |
|---|---|---|---|---|---|---|---|
| 1 | 361 | 1.00x | 390 | 1.00x | +8.1% | 3.8 | 3.8 |
| 3 | 837 | 2.32x | 449 | 1.15x | -46.3% | 4.1 | 4.1 |
| 4 | 1417 | 3.93x | 417 | 1.07x | -70.6% | 2.2 | 2.6 |

### Qwen3-4B-Instruct_Q4 (ubatch=1024)

| Cores | Base PP | vs 1c | Opt PP | vs 1c | PP gain | Base TG | Opt TG |
|---|---|---|---|---|---|---|---|
| 1 | 356 | 1.00x | 356 | 1.00x | +0.0% | 7.9 | 7.9 |
| 3 | 896 | 2.52x | 916 | 2.57x | +2.2% | 9.4 | 9.4 |
| 4 | 1265 | 3.55x | 1278 | 3.59x | +1.0% | 21.8 | 9.6 |

## Quality gate

_Quality checks were skipped for this run (--only-perf) — performance numbers alone do NOT establish correctness._

Raw logs: `/local/mnt2/workspace2/llama.cpp.ebateni/decode-split/logs/p0-20261105-181603/fa-split/logs`  ·  iq transcripts: `/local/mnt2/workspace2/llama.cpp.ebateni/decode-split/logs/p0-20261105-181603/fa-split/logs/iq_*.txt`  ·  cookie texts: `/local/mnt2/workspace2/llama.cpp.ebateni/decode-split/logs/p0-20261105-181603/fa-split/logs/cookie_*.txt`
