# llama.cpp / ggml-hexagon build-and-test results

- device: `1b531bdd`
- repo HEAD: `5a9b83120` (`ebateni/decode-split`)
- device binaries: `6e3b963e9 (ebateni/decode-split) built 2026-11-05T12:32:43-05:00`
- date: 2026-11-05T20:35:03-05:00
- reps: 1, ctx: 4096, pp-depth: 0, tg-depth: 1024
- split mode(s): row (1-core rows always run as "single" — nothing to split)

## Results

| model | cores | split | ab | ubatch | pp_tok | depth | PP t/s | PP x1c | TG t/s | TG x1c | IQ | needle | cookie | PPL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-3.2-3b-instruct-q4_0 | 1 | single | - | 1024 | 1024 | 0 | 1813.12 | 1.00x | 4.09 | 1.00x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 1 | single | - | 1024 | 1024 | 15360 | 512.51 | 1.00x | 0.89 | 1.00x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 3 | row | - | 1024 | 1024 | 0 | 4277.82 | 2.36x | 3.06 | 0.75x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 3 | row | - | 1024 | 1024 | 15360 | 1139.80 | 2.22x | 0.61 | 0.69x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 4 | row | - | 1024 | 1024 | 0 | 5434.21 | 3.00x | 4.51 | 1.10x | - | - | - | - |
| llama-3.2-3b-instruct-q4_0 | 4 | row | - | 1024 | 1024 | 15360 | 1687.02 | 3.29x | 0.59 | 0.66x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 1 | single | - | 1024 | 1024 | 0 | 1319.67 | 1.00x | 2.90 | 1.00x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 1 | single | - | 1024 | 1024 | 15360 | 355.64 | 1.00x | 3.29 | 1.00x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | row | - | 1024 | 1024 | 0 | 3163.19 | 2.40x | 3.59 | 1.24x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 3 | row | - | 1024 | 1024 | 15360 | 897.24 | 2.52x | 3.28 | 1.00x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | row | - | 1024 | 1024 | 0 | 3816.89 | 2.89x | 3.25 | 1.12x | - | - | - | - |
| Qwen3-4B-Instruct_Q4 | 4 | row | - | 1024 | 1024 | 15360 | 1193.96 | 3.36x | 3.66 | 1.11x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 1 | single | - | 1024 | 1024 | 0 | 1355.33 | 1.00x | 3.05 | 1.00x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 1 | single | - | 1024 | 1024 | 15360 | 391.21 | 1.00x | 1.84 | 1.00x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | row | - | 1024 | 1024 | 0 | 3109.44 | 2.29x | 2.91 | 0.95x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 3 | row | - | 1024 | 1024 | 15360 | 837.66 | 2.14x | 1.33 | 0.72x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | row | - | 1024 | 1024 | 0 | 4040.66 | 2.98x | 2.80 | 0.92x | - | - | - | - |
| Phi-3.5-mini-instruct-Q4_0 | 4 | row | - | 1024 | 1024 | 15360 | 845.24 | 2.16x | 1.39 | 0.76x | - | - | - | - |
| Qwen3.5-4B-Q4 | 1 | single | - | 1024 | 1024 | 0 | 1243.49 | 1.00x | 3.62 | 1.00x | - | - | - | - |
| Qwen3.5-4B-Q4 | 1 | single | - | 1024 | 1024 | 15360 | 935.10 | 1.00x | 2.51 | 1.00x | - | - | - | - |
| Qwen3.5-4B-Q4 | 3 | row | - | 1024 | 1024 | 0 | 2926.45 | 2.35x | 2.72 | 0.75x | - | - | - | - |
| Qwen3.5-4B-Q4 | 3 | row | - | 1024 | 1024 | 15360 | 2262.84 | 2.42x | 2.15 | 0.86x | - | - | - | - |
| Qwen3.5-4B-Q4 | 4 | row | - | 1024 | 1024 | 0 | 3510.38 | 2.82x | 2.44 | 0.67x | - | - | - | - |
| Qwen3.5-4B-Q4 | 4 | row | - | 1024 | 1024 | 15360 | 2872.51 | 3.07x | 2.84 | 1.13x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 1 | single | - | 1024 | 1024 | 0 | 2124.35 | 1.00x | 4.60 | 1.00x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 1 | single | - | 1024 | 1024 | 15360 | 1525.34 | 1.00x | 5.75 | 1.00x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 3 | row | - | 1024 | 1024 | 0 | 4624.11 | 2.18x | 4.37 | 0.95x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 3 | row | - | 1024 | 1024 | 15360 | 3417.53 | 2.24x | 5.43 | 0.94x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 4 | row | - | 1024 | 1024 | 0 | 5258.45 | 2.48x | 4.05 | 0.88x | - | - | - | - |
| gemma-4-E2B_q4_0-it | 4 | row | - | 1024 | 1024 | 15360 | 4080.58 | 2.68x | 4.90 | 0.85x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 1 | single | - | 1024 | 1024 | 0 | 1263.22 | 1.00x | 4.08 | 1.00x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 1 | single | - | 1024 | 1024 | 15360 | 1032.95 | 1.00x | 3.66 | 1.00x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 3 | row | - | 1024 | 1024 | 0 | 2885.06 | 2.28x | 3.68 | 0.90x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 3 | row | - | 1024 | 1024 | 15360 | 2359.69 | 2.28x | 2.46 | 0.67x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 4 | row | - | 1024 | 1024 | 0 | 3360.01 | 2.66x | 2.32 | 0.57x | - | - | - | - |
| gemma-4-E4B_q4_0-it | 4 | row | - | 1024 | 1024 | 15360 | 2865.43 | 2.77x | 3.26 | 0.89x | - | - | - | - |
| gemma-4-26B_q4_0-it | 1 | single | - | 1024 | 1024 | 0 | 641.45 | 1.00x | 2.01 | 1.00x | - | - | - | - |
| gemma-4-26B_q4_0-it | 1 | single | - | 1024 | 1024 | 15360 | 538.92 | 1.00x | 3.21 | 1.00x | - | - | - | - |
| gemma-4-26B_q4_0-it | 3 | row | - | 1024 | 1024 | 0 | 1384.25 | 2.16x | 2.08 | 1.03x | - | - | - | - |
| gemma-4-26B_q4_0-it | 3 | row | - | 1024 | 1024 | 15360 | 1170.81 | 2.17x | 2.10 | 0.65x | - | - | - | - |
| gemma-4-26B_q4_0-it | 4 | row | - | 1024 | 1024 | 0 | 1591.64 | 2.48x | 3.03 | 1.51x | - | - | - | - |
| gemma-4-26B_q4_0-it | 4 | row | - | 1024 | 1024 | 15360 | 1420.15 | 2.64x | 1.53 | 0.48x | - | - | - | - |

## Quality gate

_Quality checks were skipped for this run (--only-perf) — performance numbers alone do NOT establish correctness._

Raw logs: `/local/mnt2/workspace2/llama.cpp.ebateni/decode-split/logs/p0-20261105-181603/prof/logs`  ·  iq transcripts: `/local/mnt2/workspace2/llama.cpp.ebateni/decode-split/logs/p0-20261105-181603/prof/logs/iq_*.txt`  ·  cookie texts: `/local/mnt2/workspace2/llama.cpp.ebateni/decode-split/logs/p0-20261105-181603/prof/logs/cookie_*.txt`
