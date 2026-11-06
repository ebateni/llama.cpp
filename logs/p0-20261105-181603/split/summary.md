# llama.cpp / ggml-hexagon build-and-test results

- device: `1b531bdd`
- repo HEAD: `5b52d14e9` (`ebateni/decode-split`)
- device binaries: `6e3b963e9 (ebateni/decode-split) built 2026-11-05T12:32:43-05:00`
- date: 2026-11-06T07:59:24-05:00
- reps: 5, ctx: 4096, pp-depth: 0, tg-depth: 1024
- split mode(s): row,tensor (1-core rows always run as "single" — nothing to split)

## Results

| model | cores | split | ab | ubatch | pp_tok | depth | PP t/s | PP x1c | TG t/s | TG x1c | IQ | needle | cookie | PPL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Phi-3.5-mini-instruct-Q4_0 | 1 | single | - | 1024 | 1024 | 0 | 1325.39 | 1.00x | 13.77 | 1.00x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 1 | single | - | 1024 | 1024 | 15360 | 361.24 | 1.00x | 2.47 | 1.00x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | row | - | 1024 | 1024 | 0 | 3016.95 | 2.28x | 18.86 | 1.37x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | row | - | 1024 | 1024 | 15360 | 833.92 | 2.31x | 4.08 | 1.65x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | tensor | - | 1024 | 1024 | 0 | 2644.38 | 2.00x | 32.17 | 2.34x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | tensor | - | 1024 | 1024 | 15360 | 1008.50 | 2.79x | 6.73 | 2.72x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | row | - | 1024 | 1024 | 0 | 4193.70 | 3.16x | 36.94 | 2.68x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | row | - | 1024 | 1024 | 15360 | 1414.89 | 3.92x | 10.98 | 4.45x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | tensor | - | 1024 | 1024 | 0 | 2722.80 | 2.05x | 39.54 | 2.87x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | tensor | - | 1024 | 1024 | 15360 | 1128.61 | 3.12x | 9.03 | 3.66x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 1 | single | - | 1024 | 1024 | 0 | 1335.79 | 1.00x | 18.33 | 1.00x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 1 | single | - | 1024 | 1024 | 15360 | 355.86 | 1.00x | 7.88 | 1.00x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | row | - | 1024 | 1024 | 0 | 3141.85 | 2.35x | 29.88 | 1.63x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | row | - | 1024 | 1024 | 15360 | 915.87 | 2.57x | 9.42 | 1.20x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | tensor | - | 1024 | 1024 | 0 | 2646.78 | 1.98x | 34.14 | 1.86x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | tensor | - | 1024 | 1024 | 15360 | 890.78 | 2.50x | 17.58 | 2.23x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | row | - | 1024 | 1024 | 0 | 3853.04 | 2.88x | 39.68 | 2.16x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | row | - | 1024 | 1024 | 15360 | 1275.56 | 3.58x | 21.66 | 2.75x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | tensor | - | 1024 | 1024 | 0 | 2887.64 | 2.16x | 33.76 | 1.84x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | tensor | - | 1024 | 1024 | 15360 | 1114.19 | 3.13x | 15.80 | 2.01x | - | - | - | - |

## Split-mode comparison (per model / cores / ubatch)

| model | cores | split | ab | ubatch | pp_tok | depth | PP t/s | PP x1c | TG t/s | TG x1c | IQ | needle | cookie | PPL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Phi-3.5-mini-instruct-Q4_0 | 3 | row | - | 1024 | 1024 | 0 | 3016.95 | 2.28x | 18.86 | 1.37x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | row | - | 1024 | 1024 | 15360 | 833.92 | 2.31x | 4.08 | 1.65x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | tensor | - | 1024 | 1024 | 0 | 2644.38 | 2.00x | 32.17 | 2.34x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | tensor | - | 1024 | 1024 | 15360 | 1008.50 | 2.79x | 6.73 | 2.72x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | row | - | 1024 | 1024 | 0 | 4193.70 | 3.16x | 36.94 | 2.68x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | row | - | 1024 | 1024 | 15360 | 1414.89 | 3.92x | 10.98 | 4.45x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | tensor | - | 1024 | 1024 | 0 | 2722.80 | 2.05x | 39.54 | 2.87x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | tensor | - | 1024 | 1024 | 15360 | 1128.61 | 3.12x | 9.03 | 3.66x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | row | - | 1024 | 1024 | 0 | 3141.85 | 2.35x | 29.88 | 1.63x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | row | - | 1024 | 1024 | 15360 | 915.87 | 2.57x | 9.42 | 1.20x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | tensor | - | 1024 | 1024 | 0 | 2646.78 | 1.98x | 34.14 | 1.86x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | tensor | - | 1024 | 1024 | 15360 | 890.78 | 2.50x | 17.58 | 2.23x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | row | - | 1024 | 1024 | 0 | 3853.04 | 2.88x | 39.68 | 2.16x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | row | - | 1024 | 1024 | 15360 | 1275.56 | 3.58x | 21.66 | 2.75x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | tensor | - | 1024 | 1024 | 0 | 2887.64 | 2.16x | 33.76 | 1.84x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | tensor | - | 1024 | 1024 | 15360 | 1114.19 | 3.13x | 15.80 | 2.01x | - | - | - | - |

## Quality gate

_Quality checks were skipped for this run (--only-perf) — performance numbers alone do NOT establish correctness._

Raw logs: `/local/mnt2/workspace2/llama.cpp.ebateni/decode-split/logs/p0-20261105-181603/split/logs`  ·  iq transcripts: `/local/mnt2/workspace2/llama.cpp.ebateni/decode-split/logs/p0-20261105-181603/split/logs/iq_*.txt`  ·  cookie texts: `/local/mnt2/workspace2/llama.cpp.ebateni/decode-split/logs/p0-20261105-181603/split/logs/cookie_*.txt`
