# llama.cpp / ggml-hexagon build-and-test results

- device: `1b531bdd`
- repo HEAD: `485f98ca6` (`ebateni/decode-split`)
- device binaries: `6e3b963e9 (ebateni/decode-split) built 2026-11-05T12:32:43-05:00`
- date: 2026-11-06T05:07:04-05:00
- reps: 5, ctx: 4096, pp-depth: 0, tg-depth: 1024
- split mode(s): row (1-core rows always run as "single" — nothing to split)
- A/B variable: `GGML_HEXAGON_OPPOLL` = 0,1

## Results

| model | cores | split | GGML_HEXAGON_OPPOLL | ubatch | pp_tok | depth | PP t/s | PP x1c | TG t/s | TG x1c | IQ | needle | cookie | PPL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-3.2-3b-instruct-q4_0 | 1 | single | 0 | 1024 | 1024 | 0 | 1812.99 | 1.00x | 24.40 | 1.00x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 1 | single | 1 | 1024 | 1024 | 0 | 1813.51 | 1.00x | 24.44 | 1.00x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 1 | single | 0 | 1024 | 1024 | 15360 | 511.52 | 1.00x | 11.36 | 1.00x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 1 | single | 1 | 1024 | 1024 | 15360 | 511.67 | 1.00x | 11.55 | 1.00x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 3 | row | 0 | 1024 | 1024 | 0 | 4299.62 | 2.37x | 48.01 | 1.97x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 3 | row | 1 | 1024 | 1024 | 0 | 4297.76 | 2.37x | 46.39 | 1.90x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 3 | row | 0 | 1024 | 1024 | 15360 | 1199.70 | 2.35x | 18.61 | 1.64x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 3 | row | 1 | 1024 | 1024 | 15360 | 1198.58 | 2.34x | 18.63 | 1.61x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 4 | row | 0 | 1024 | 1024 | 0 | 5377.03 | 2.97x | 50.58 | 2.07x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 4 | row | 1 | 1024 | 1024 | 0 | 5508.56 | 3.04x | 52.63 | 2.15x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 4 | row | 0 | 1024 | 1024 | 15360 | 1845.83 | 3.61x | 23.11 | 2.03x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 4 | row | 1 | 1024 | 1024 | 15360 | 1849.18 | 3.61x | 23.08 | 2.00x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 1 | single | 0 | 1024 | 1024 | 0 | 1321.91 | 1.00x | 18.33 | 1.00x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 1 | single | 1 | 1024 | 1024 | 0 | 1335.76 | 1.00x | 17.56 | 1.00x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 1 | single | 0 | 1024 | 1024 | 15360 | 353.11 | 1.00x | 7.03 | 1.00x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 1 | single | 1 | 1024 | 1024 | 15360 | 353.19 | 1.00x | 7.04 | 1.00x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | row | 0 | 1024 | 1024 | 0 | 3135.44 | 2.37x | 28.56 | 1.56x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | row | 1 | 1024 | 1024 | 0 | 3131.37 | 2.34x | 28.64 | 1.63x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | row | 0 | 1024 | 1024 | 15360 | 899.21 | 2.55x | 8.31 | 1.18x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | row | 1 | 1024 | 1024 | 15360 | 920.66 | 2.61x | 9.42 | 1.34x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | row | 0 | 1024 | 1024 | 0 | 3780.53 | 2.86x | 37.71 | 2.06x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | row | 1 | 1024 | 1024 | 0 | 3749.30 | 2.81x | 37.66 | 2.14x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | row | 0 | 1024 | 1024 | 15360 | 1206.09 | 3.42x | 15.27 | 2.17x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | row | 1 | 1024 | 1024 | 15360 | 1206.34 | 3.42x | 15.28 | 2.17x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 1 | single | 0 | 1024 | 1024 | 0 | 1355.47 | 1.00x | 15.10 | 1.00x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 1 | single | 1 | 1024 | 1024 | 0 | 1355.12 | 1.00x | 15.11 | 1.00x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 1 | single | 0 | 1024 | 1024 | 15360 | 386.79 | 1.00x | 2.47 | 1.00x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 1 | single | 1 | 1024 | 1024 | 15360 | 360.79 | 1.00x | 2.48 | 1.00x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | row | 0 | 1024 | 1024 | 0 | 3020.25 | 2.23x | 18.88 | 1.25x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | row | 1 | 1024 | 1024 | 0 | 3011.71 | 2.22x | 18.93 | 1.25x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | row | 0 | 1024 | 1024 | 15360 | 595.12 | 1.54x | 2.60 | 1.05x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | row | 1 | 1024 | 1024 | 15360 | 591.85 | 1.64x | 2.60 | 1.05x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | row | 0 | 1024 | 1024 | 0 | 4066.81 | 3.00x | 37.00 | 2.45x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | row | 1 | 1024 | 1024 | 0 | 4166.82 | 3.07x | 29.44 | 1.95x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | row | 0 | 1024 | 1024 | 15360 | 838.61 | 2.17x | 2.23 | 0.90x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | row | 1 | 1024 | 1024 | 15360 | 1417.07 | 3.93x | 11.01 | 4.44x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 1 | single | 0 | 1024 | 1024 | 0 | 2119.85 | 1.00x | 33.62 | 1.00x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 1 | single | 1 | 1024 | 1024 | 0 | 2131.41 | 1.00x | 33.71 | 1.00x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 1 | single | 0 | 1024 | 1024 | 15360 | 1539.15 | 1.00x | 28.68 | 1.00x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 1 | single | 1 | 1024 | 1024 | 15360 | 1532.79 | 1.00x | 28.71 | 1.00x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 3 | row | 0 | 1024 | 1024 | 0 | 4626.30 | 2.18x | 56.98 | 1.69x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 3 | row | 1 | 1024 | 1024 | 0 | 4620.67 | 2.17x | 56.83 | 1.69x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 3 | row | 0 | 1024 | 1024 | 15360 | 3463.44 | 2.25x | 42.23 | 1.47x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 3 | row | 1 | 1024 | 1024 | 15360 | 3441.89 | 2.25x | 43.85 | 1.53x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 4 | row | 0 | 1024 | 1024 | 0 | 5259.35 | 2.48x | 58.46 | 1.74x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 4 | row | 1 | 1024 | 1024 | 0 | 5237.69 | 2.46x | 59.13 | 1.75x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 4 | row | 0 | 1024 | 1024 | 15360 | 4147.66 | 2.69x | 43.61 | 1.52x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 4 | row | 1 | 1024 | 1024 | 15360 | 4103.67 | 2.68x | 43.67 | 1.52x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 1 | single | 0 | 1024 | 1024 | 0 | 1263.20 | 1.00x | 18.28 | 1.00x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 1 | single | 1 | 1024 | 1024 | 0 | 1272.35 | 1.00x | 17.63 | 1.00x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 1 | single | 0 | 1024 | 1024 | 15360 | 1038.38 | 1.00x | 14.94 | 1.00x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 1 | single | 1 | 1024 | 1024 | 15360 | 1038.49 | 1.00x | 14.96 | 1.00x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 3 | row | 0 | 1024 | 1024 | 0 | 2879.84 | 2.28x | 32.53 | 1.78x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 3 | row | 1 | 1024 | 1024 | 0 | 2905.87 | 2.28x | 32.61 | 1.85x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 3 | row | 0 | 1024 | 1024 | 15360 | 2371.78 | 2.28x | 24.36 | 1.63x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 3 | row | 1 | 1024 | 1024 | 15360 | 2374.30 | 2.29x | 24.40 | 1.63x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 4 | row | 0 | 1024 | 1024 | 0 | 3363.08 | 2.66x | 37.46 | 2.05x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 4 | row | 1 | 1024 | 1024 | 0 | 3358.20 | 2.64x | 36.55 | 2.07x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 4 | row | 0 | 1024 | 1024 | 15360 | 2883.67 | 2.78x | 31.52 | 2.11x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 4 | row | 1 | 1024 | 1024 | 15360 | 2888.16 | 2.78x | 31.63 | 2.11x | - | - | - | - |

## PP delta (GGML_HEXAGON_OPPOLL=0 -> 1), per model / cores / ubatch (split=row)

If the percentage shrinks as ubatch grows, the change and ubatch are NOT additive.

| model | cores | ubatch | pp_tok | depth | PP GGML_HEXAGON_OPPOLL=0 | PP GGML_HEXAGON_OPPOLL=1 | delta |
|---|---|---|---|---|---|---|---|
| gemma-4-E2B_q4_0-it | 1 | 1024 | 1024 | 0 | 2119.8 | 2131.4 | +0.5% |
| gemma-4-E2B_q4_0-it | 1 | 1024 | 1024 | 15360 | 1539.2 | 1532.8 | -0.4% |
| gemma-4-E2B_q4_0-it | 3 | 1024 | 1024 | 0 | 4626.3 | 4620.7 | -0.1% |
| gemma-4-E2B_q4_0-it | 3 | 1024 | 1024 | 15360 | 3463.4 | 3441.9 | -0.6% |
| gemma-4-E2B_q4_0-it | 4 | 1024 | 1024 | 0 | 5259.4 | 5237.7 | -0.4% |
| gemma-4-E2B_q4_0-it | 4 | 1024 | 1024 | 15360 | 4147.7 | 4103.7 | -1.1% |
| gemma-4-E4B_q4_0-it | 1 | 1024 | 1024 | 0 | 1263.2 | 1272.3 | +0.7% |
| gemma-4-E4B_q4_0-it | 1 | 1024 | 1024 | 15360 | 1038.4 | 1038.5 | +0.0% |
| gemma-4-E4B_q4_0-it | 3 | 1024 | 1024 | 0 | 2879.8 | 2905.9 | +0.9% |
| gemma-4-E4B_q4_0-it | 3 | 1024 | 1024 | 15360 | 2371.8 | 2374.3 | +0.1% |
| gemma-4-E4B_q4_0-it | 4 | 1024 | 1024 | 0 | 3363.1 | 3358.2 | -0.1% |
| gemma-4-E4B_q4_0-it | 4 | 1024 | 1024 | 15360 | 2883.7 | 2888.2 | +0.2% |
| llama-3.2-3b-instruct-q4_0 | 1 | 1024 | 1024 | 0 | 1813.0 | 1813.5 | +0.0% |
| llama-3.2-3b-instruct-q4_0 | 1 | 1024 | 1024 | 15360 | 511.5 | 511.7 | +0.0% |
| llama-3.2-3b-instruct-q4_0 | 3 | 1024 | 1024 | 0 | 4299.6 | 4297.8 | -0.0% |
| llama-3.2-3b-instruct-q4_0 | 3 | 1024 | 1024 | 15360 | 1199.7 | 1198.6 | -0.1% |
| llama-3.2-3b-instruct-q4_0 | 4 | 1024 | 1024 | 0 | 5377.0 | 5508.6 | +2.4% |
| llama-3.2-3b-instruct-q4_0 | 4 | 1024 | 1024 | 15360 | 1845.8 | 1849.2 | +0.2% |
| Phi-3.5-mini-instruct-Q4_0 | 1 | 1024 | 1024 | 0 | 1355.5 | 1355.1 | -0.0% |
| Phi-3.5-mini-instruct-Q4_0 | 1 | 1024 | 1024 | 15360 | 386.8 | 360.8 | -6.7% |
| Phi-3.5-mini-instruct-Q4_0 | 3 | 1024 | 1024 | 0 | 3020.2 | 3011.7 | -0.3% |
| Phi-3.5-mini-instruct-Q4_0 | 3 | 1024 | 1024 | 15360 | 595.1 | 591.9 | -0.5% |
| Phi-3.5-mini-instruct-Q4_0 | 4 | 1024 | 1024 | 0 | 4066.8 | 4166.8 | +2.5% |
| Phi-3.5-mini-instruct-Q4_0 | 4 | 1024 | 1024 | 15360 | 838.6 | 1417.1 | +69.0% |
| Qwen3-4B-Instruct_Q4 | 1 | 1024 | 1024 | 0 | 1321.9 | 1335.8 | +1.0% |
| Qwen3-4B-Instruct_Q4 | 1 | 1024 | 1024 | 15360 | 353.1 | 353.2 | +0.0% |
| Qwen3-4B-Instruct_Q4 | 3 | 1024 | 1024 | 0 | 3135.4 | 3131.4 | -0.1% |
| Qwen3-4B-Instruct_Q4 | 3 | 1024 | 1024 | 15360 | 899.2 | 920.7 | +2.4% |
| Qwen3-4B-Instruct_Q4 | 4 | 1024 | 1024 | 0 | 3780.5 | 3749.3 | -0.8% |
| Qwen3-4B-Instruct_Q4 | 4 | 1024 | 1024 | 15360 | 1206.1 | 1206.3 | +0.0% |

## Cross-core scaling (GGML_HEXAGON_OPPOLL=0=Base vs GGML_HEXAGON_OPPOLL=1=Opt), per model (split=row)

Uses the largest ubatch tested for each model. "vs 1c" is that series's own
speedup over its 1-core result; PP gain is Opt vs Base at that core count.

### gemma-4-E2B_q4_0-it (ubatch=1024)

| Cores | Base PP | vs 1c | Opt PP | vs 1c | PP gain | Base TG | Opt TG |
|---|---|---|---|---|---|---|---|
| 1 | 1539 | 1.00x | 1533 | 1.00x | -0.4% | 28.7 | 28.7 |
| 3 | 3463 | 2.25x | 3442 | 2.25x | -0.6% | 42.2 | 43.9 |
| 4 | 4148 | 2.69x | 4104 | 2.68x | -1.1% | 43.6 | 43.7 |

### gemma-4-E4B_q4_0-it (ubatch=1024)

| Cores | Base PP | vs 1c | Opt PP | vs 1c | PP gain | Base TG | Opt TG |
|---|---|---|---|---|---|---|---|
| 1 | 1038 | 1.00x | 1038 | 1.00x | +0.0% | 14.9 | 15.0 |
| 3 | 2372 | 2.28x | 2374 | 2.29x | +0.1% | 24.4 | 24.4 |
| 4 | 2884 | 2.78x | 2888 | 2.78x | +0.2% | 31.5 | 31.6 |

### llama-3.2-3b-instruct-q4_0 (ubatch=1024)

| Cores | Base PP | vs 1c | Opt PP | vs 1c | PP gain | Base TG | Opt TG |
|---|---|---|---|---|---|---|---|
| 1 | 512 | 1.00x | 512 | 1.00x | +0.0% | 11.4 | 11.6 |
| 3 | 1200 | 2.35x | 1199 | 2.34x | -0.1% | 18.6 | 18.6 |
| 4 | 1846 | 3.61x | 1849 | 3.61x | +0.2% | 23.1 | 23.1 |

### Phi-3.5-mini-instruct-Q4_0 (ubatch=1024)

| Cores | Base PP | vs 1c | Opt PP | vs 1c | PP gain | Base TG | Opt TG |
|---|---|---|---|---|---|---|---|
| 1 | 387 | 1.00x | 361 | 1.00x | -6.7% | 2.5 | 2.5 |
| 3 | 595 | 1.54x | 592 | 1.64x | -0.5% | 2.6 | 2.6 |
| 4 | 839 | 2.17x | 1417 | 3.93x | +69.0% | 2.2 | 11.0 |

### Qwen3-4B-Instruct_Q4 (ubatch=1024)

| Cores | Base PP | vs 1c | Opt PP | vs 1c | PP gain | Base TG | Opt TG |
|---|---|---|---|---|---|---|---|
| 1 | 353 | 1.00x | 353 | 1.00x | +0.0% | 7.0 | 7.0 |
| 3 | 899 | 2.55x | 921 | 2.61x | +2.4% | 8.3 | 9.4 |
| 4 | 1206 | 3.42x | 1206 | 3.42x | +0.0% | 15.3 | 15.3 |

## Quality gate

_Quality checks were skipped for this run (--only-perf) — performance numbers alone do NOT establish correctness._

Raw logs: `/local/mnt2/workspace2/llama.cpp.ebateni/decode-split/logs/p0-20261105-181603/oppoll/logs`  ·  iq transcripts: `/local/mnt2/workspace2/llama.cpp.ebateni/decode-split/logs/p0-20261105-181603/oppoll/logs/iq_*.txt`  ·  cookie texts: `/local/mnt2/workspace2/llama.cpp.ebateni/decode-split/logs/p0-20261105-181603/oppoll/logs/cookie_*.txt`
