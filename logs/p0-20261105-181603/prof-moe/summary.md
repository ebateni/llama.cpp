# llama.cpp / ggml-hexagon build-and-test results

- device: `1b531bdd`
- repo HEAD: `96b97ef7c` (`ebateni/decode-split`)
- device binaries: `6e3b963e9 (ebateni/decode-split) built 2026-11-05T12:32:43-05:00`
- date: 2026-11-05T20:51:54-05:00
- reps: 1, ctx: 4096, pp-depth: 0, tg-depth: 1024
- split mode(s): row (1-core rows always run as "single" — nothing to split)

## Results

| model | cores | split | ab | ubatch | pp_tok | depth | PP t/s | PP x1c | TG t/s | TG x1c | IQ | needle | cookie | PPL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-35B-A3B-UD-Q4_K_M | 1 | single | - | 1024 | 1024 | 0 | 466.88 | 1.00x | 15.15 | 1.00x | - | - | - | - |
| Qwen3.5-35B-A3B-UD-Q4_K_M | 1 | single | - | 1024 | 1024 | 15360 | 382.03 | 1.00x | 13.22 | 1.00x | - | - | - | - |
| Qwen3.5-35B-A3B-UD-Q4_K_M | 3 | row | - | 1024 | 1024 | 0 | 1013.68 | 2.17x | 16.96 | 1.12x | - | - | - | - |
| Qwen3.5-35B-A3B-UD-Q4_K_M | 3 | row | - | 1024 | 1024 | 15360 | NA | NA | NA | NA | - | - | - | - |
| Qwen3.5-35B-A3B-UD-Q4_K_M | 4 | row | - | 1024 | 1024 | 0 | 1138.73 | 2.44x | 15.44 | 1.02x | - | - | - | - |
| Qwen3.5-35B-A3B-UD-Q4_K_M | 4 | row | - | 1024 | 1024 | 15360 | NA | NA | NA | NA | - | - | - | - |

## Quality gate

_Quality checks were skipped for this run (--only-perf) — performance numbers alone do NOT establish correctness._

Raw logs: `/local/mnt2/workspace2/llama.cpp.ebateni/decode-split/logs/p0-20261105-181603/prof-moe/logs`  ·  iq transcripts: `/local/mnt2/workspace2/llama.cpp.ebateni/decode-split/logs/p0-20261105-181603/prof-moe/logs/iq_*.txt`  ·  cookie texts: `/local/mnt2/workspace2/llama.cpp.ebateni/decode-split/logs/p0-20261105-181603/prof-moe/logs/cookie_*.txt`
