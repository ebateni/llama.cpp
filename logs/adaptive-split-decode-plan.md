# Adaptive per-stage split for decode on Hexagon mdev — plan and work log

AUTOSP-100680, Phase 2 (decode; prefill is Phase 1, [`adaptive-split-plan.md`](adaptive-split-plan.md)).
Branch `ebateni/decode-split` (from upstream/master `3f8af15a76`; revisions before 2026-11-05 were on `ebateni/adaptive-split`). Device `1b531bdd`, 4 NSPs, row split
(`GGML_HEXAGON_DEVICES=HTP0[0-3]`).

This file is the living plan and history. It is updated and pushed after every step.
Code references are relative to `ggml/src/ggml-hexagon/` on this branch.

_Last updated: 2026-11-05 — revision 2 (§0) replaces the phase order of §3 with P0–P6. P0 tooling added: harness `--hex-profile-tg N`, analyzer `--select decode`._

_Previous: 2026-10-30 — initial plan from a code reading and the TG numbers already in `logs/`. Nothing in this file has been measured specifically for decode yet. D0 (decode profiling) comes first._

---

## 0. Revision 2 (2026-11-05): review against upstream `3f8af15a76` and phases P0–P6

### R0. Context

**Background**
- Phase 1 (prefill) is closed.
  - M1 (the FA team split) was upstreamed as #31055 (`78a8ae14be`).
  - M2–M4 moved to fusion ticket F (`ebateni/adaptive-fusion`).
  - M5 was deferred.
- `logs/adaptive-split-decode-plan.md` (written 2026-10-30, D0–D10) was based on reading `ebateni/adaptive-split`, which sits on `280141e6d`. Its numbers come from builds older than #31055.
- This review checks it against current upstream (host and DSP code at `3f8af15a76`, read with `git show`) and against the latest TG data (`llama.cpp.qualcomm/logs/cmp5-{upstream,weihuan,pr478}`, binaries `6c4459104`, TG at depth 1024, 5 reps). It then turns it into phases that can be prototyped one at a time.

**Goal:** 4c row-split TG well above today's ~2.0x, without regressing 1c, PP or quality. The design must also hold at 3c.

### R1. Review: what still holds, what changed, what is missing

#### Plan claims checked against upstream/master

| Plan | Status at `3f8af15a76` | Effect on the plan |
|---|---|---|
| F1 GEMV FEAT split in 32-row chunks, full activation on every NSP | **Holds** (`matmul-ops.c:1739`, `:481`, `:1942`) | none |
| F2 HMX at m>4 splits tokens with chunk 1; no FEAT option | **Holds** (`htp-kparams.cpp:676-683`, `matmul-ops.c:2995/3685`) | D8 is still valid |
| F3 flush of src + whole dst marked dirty + barrier on every op; full L2 clean at batch start and end; no barrier skip | **Holds**, and the end of a batch adds one more barrier (`main.c:1237/1253/1255/1312/1365/1367`) | D2 is still valid. See N2, which is the bigger issue |
| F4 SOLO ops at 1 row | **Partly fixed upstream** (`f0fb5984b0` collapse): elementwise unary, split-form GLU and same-shape ADD/MUL now split. **Still SOLO:** RMS_NORM(+MUL)/NORM, row-broadcast binary, ROPE-K with n_kv<4, GET_ROWS, SET_ROWS, ARGSORT/TOP_K, single-tensor GLU, row-variant CPY | **Narrow D3.** Its main value is as an enabler for D2 chains (estimate) |
| F5 FA decode | **Changed.** At M=1 the HMX path is now chosen by S/DK/G (`htp-kparams.cpp:306-341`). Gemma (DK 256/512) is always HMX. In the team split, members>0 return when there is 1 Q-block (`flash-attn-ops.c:2111-2116`). HVX now groups up to 8 q-heads per KV head inside a thread, so the K/V re-read is smaller than the plan assumed. There is still no split-KV anywhere | **D6 matters more** (see N1). Its HVX part (the K/V re-read) matters less |
| F6 MoE decode: HVX MMID, a 32-row slice of every expert per NSP | **Holds.** `caa8191df1` adds skipping of -1 ids and zeroing; the expert split is still HMX-only (`matmul-ops.c:4369-4387`, `:3819`) | D7 is still valid |
| F7 host re-enqueue on every token; OPBATCH 1280 | A uid hit skips only fusion tagging, kparams and repack; `enqueue_op` still runs for every node with `try_fuse` (`ggml-hexagon.cpp:2382-2433`). **OPBATCH is now 2048** (`:147`). No descriptor or batch replay | D1 is down to the descriptor cache, and only if D0 shows that host time matters |
| "Tensor TG is below row" (reason for dropping tensor split) | **Not true for every model** (cmp5): Phi-3.5 4c tensor **40.3** vs row 30.0; Qwen3-4B 3c 34.9 vs 28.4; Qwen3-VL 3c 32.9 vs 28.5 | Use tensor TG as a lower-bound target. Keep principle 1 (Hexagon side) |

#### New findings the plan is missing

- **N1: at decode, the FA team split degenerates to one NSP per team.** There is 1 Q-block, so only member 0 works.
  - At 4c: E2B (1 KV head) runs FA on NSP0 only; E4B, 12B and 26B (2 KV heads) on 2 of 4 NSPs.
  - At **3c**, any model on the HMX FA path with gcd(n_kv,3)=1 runs FA on NSP0 only.
    - This fits the data: Qwen3-4B (8 KV, G=4, so HMX) at 3c is 1.60x; Phi-3.5 (32 KV) at 3c is **1.39x**.
    - llama-3.2-3b (G=3, not tile-aligned, so it takes the HVX q-row split) is fine at 1.91x.
  - **Split-KV (D6) is the fix, and it becomes the top kernel item.**
- **N2: dirty marks the whole KV cache, so every FA can trigger full L2 flushes.**
  - SET_ROWS writes the KV cache with **DMA** (`set-rows-ops.c:96`). Yet `htp_dcache_mark_dirty_tensors` marks the entire dst range (`htp-dcache.c:107`), i.e. the whole layer cache, on **every** NSP, including the three that did not run the op (SOLO).
  - The next FA's K/V views overlap that range, and the evicted size is above `HEX_L2_FLUSH_ALL_THRESHOLD` (4 MB). The result is `flush_all_dcache` (INVALIDATE_ALL + l2fetch footprint), possibly twice per layer per NSP.
  - The same pattern applies to any DMA-only writer.
  - Weihuan's `opt_nodirty` (skip the dirty record for DMA-only outputs) is the matching fix. Weihuan shows Phi 4c TG **+35%** with no change at 1c. That is consistent with this explanation but not proven. D0 confirms it with L2FLUSH trace events.
- **N3: 3c is a first-class case.** PR 478 targets 3 HTPs, and 3c TG is 1.29–1.91x. D0 and every A/B must include 3c.
- **N4: the base has moved.** `ebateni/adaptive-split` is 4 commits behind its origin, sits on `280141e6d`, and M1 is now upstream. Prototype on a fresh branch from `upstream/master`.

#### Estimates that look off
- **D3 (SOLO removal) on its own is small.** A 3K-float RMS norm takes ~1–2 µs, so removing SOLO time is about 100 ops × 1.5 µs, under 1% of a 20 ms token. It pays off only together with D2 (no barrier) or as REPL.
- **D9 is not a 4c lever.** At 4c each NSP streams ~24 GB/s, well under one NSP's ceiling.
- **The D2 gain should be stated as a range from D0 data:** about 500 ops × 2.5 µs ≈ 1.2 ms per 20 ms token, roughly 6%, before flushes.

### R2. Revised phases (each one: knob default off, A/B in one binary, owner runs the device tests)

Branch: `ebateni/decode-split` from `upstream/master` `3f8af15a76`.
- Carry over the harness and `scripts/snapdragon/mdev-profile-analyze.py`.
- Move the decode plan doc to the new branch and keep it as the living log.
- Follow the single-harness rule: after a harness edit, sync every copy and push from `llama.cpp.ebateni/llama.cpp` (`ebateni/fusions`).

#### P0: Measure (D0 + a sweep of existing knobs, no kernel code)
- **Harness:** add `--hex-profile-tg N` so the TG bench is profiled (today only PP is). The local uncommitted TG-verbose edit in `plan-doc/logs/` must be reconciled into the canonical harness first.
- **Analyzer:** add `--select decode`. It picks the OPBATCH whose ops have `ne1 == 1` and reports, per token:
  - DSP graph time;
  - host time (token time minus DSP time);
  - ops and batches;
  - FENCE / L2FLUSH time;
  - SOLO-op time;
  - imbalance;
  - per-op top-10.
- **Models:** llama-3.2-3b, Qwen3-4B, Phi-3.5-mini, Qwen3.5-4B, Gemma-4-E2B, Gemma-4-E4B, Gemma-4-26B, Qwen3.5-35B-A3B (profile 1 only).
- **Configs:** 1c/3c/4c, depth 1k and 16k.
- **Zero-code knob A/Bs** (each answers one question):
  - `FA_SELECT=1` (HVX FA, which splits q-rows across all NSPs) vs 2: how much N1 costs, and a quick bound for Gemma and 3c.
  - `OPPOLL=1` vs 0: completion latency per token.
  - `FA_SPLIT=0` vs 1: team split at decode.
  - Tensor vs row for Phi and Qwen3-4B: a diagnostic target.
- **Output:** fill §5 of the decode doc, then re-rank P1–P6 by measured ms. **Exit:** every model has a ms breakdown that accounts for at least 90% of the 4c token time.

#### P1: Precise dirty tracking (N2), knob `GGML_HEXAGON_MDEV_DIRTY`
- Two rules:
  - Ops that write their dst only by DMA (SET_ROWS; the DMA CPY paths) skip `mark_dirty`.
  - An NSP that executed nothing for an op (SOLO non-owner, or `nblk == 0`) skips `mark_dirty`.
- **Optional (level 2):** mark only this NSP's written slice. The partition range comes from the op's `htp_tensor_mdev_partition` result.
- **Correctness rule (put it in the doc):**
  - A cache reader still needs a range invalidated if another NSP DMA'd into it after this NSP cached it.
  - Keep the batch-start INVALIDATE_ALL.
  - Allow the skip only when every in-batch reader of that tensor reads by DMA (FA K/V, GEMV weights), as weihuan's `opt_nodirty` does. A host-side flag (`HTP_TENSOR_DMA_ONLY` on the tensor desc) is computed in `ggml-hexagon.cpp` from the batch's consumers.
- **Files:**
  - `htp/htp-dcache.c` (`htp_dcache_mark_dirty_tensors`)
  - `htp/main.c` (`proc_op_req`)
  - `htp/htp-ops.h` (flag bit)
  - `ggml-hexagon.cpp` (consumer scan in the op queue flush)
- **Expected:** gains at depth and on high-KV models (Phi, llama d16k). 1c may gain too.

#### P2: Split-KV flash decoding (D6, N1), knob `GGML_HEXAGON_FA_SPLIT=2`
- **When it applies:** at M ≤ Br (1 Q-block), when the team split or the Q-block split would leave NSPs idle.
- **Work split:** each team member takes a contiguous range of KV blocks (host computes per-member block base and rem into the FA kparams, `htp-kparams.cpp:401-416`). It writes partial (O_unnorm, m, l) for its heads into a shared DDR scratch.
- **Scratch:** allocate it from the session's shared fence buffer slot allocator (`ggml_hexagon_fence_buffer::alloc_slot`, `ggml-hexagon.cpp:569-627`), sized n_members × n_heads × (DV+2) f32.
- **Combine:**
  - A team barrier is placed inside the op, using the existing `htp_mdev_group_barrier`. There is precedent for barriers inside ops: `op_fence` and `CPY_FENCE`.
  - Then a combine pass split by heads (or by member 0 for tiny cases) writes dst.
  - The DMA flush of partials happens before the barrier.
- **Paths:** HMX decode path (`flash-attn-ops.c:2096-2118`) first, then the HVX path (`:2761`). Inside an NSP, the HVX split-KV across threads reuses the same combine.
- **Gates:** sinks, softcap and ALiBi must combine correctly. Sinks add to l once, in the combine. The mask is per-KV, so it is local.
- **Tests:**
  - Add test-backend-ops FA cases: M = 1/2/8, n_kv 1/2/3/8, S 256..16k, sinks 0/1.
  - Gemma TG at d1k/d16k at 3c/4c, plus Qwen3-4B and Phi at 3c.
- **Expected:** Gemma 4c E2B and 3c Qwen3-4B / Phi close most of the gap to the q-row-split/tensor numbers.

#### P3: Barrier elision + REPL (D2 + narrowed D3), knob `GGML_HEXAGON_MDEV_SYNC` (0 / 1 / 2)
- **Level 1:** the host flags `HTP_OPFLAGS_NOSYNC` when op k+1 on each NSP reads only rows that the same NSP wrote in op k (same partition function and unit). The DSP then skips the barrier and the src flush; dirty ranges carry forward.
  - Examples: GEMV slice → split GLU / same-shape MUL / SCALE; MUL_MAT_NX → split GLU.
  - Requires the host to replicate the DSP partition math (`htp_tensor_mdev_partition`, `htp-tensor.h:98-127`) in a host helper.
- **REPL:** the remaining SOLO tiny ops (RMS_NORM(+MUL), row-broadcast MUL/ADD, ROPE-K, router TOP_K) run on every NSP; each NSP writes only its column slice (128B-line aligned), or NSP0 writes when the op is below the line granularity.
  - Then GEMV → ADD → RMS_NORM → GEMV needs one barrier, not three.
- **Level 2 (D5) is later:** head-affine attention block.
- **Files:**
  - `htp/main.c`
  - `htp/htp-ops.h`
  - `ggml-hexagon.cpp` or a new pass in `htp-fusion.cpp`-style tagging
  - per-op partitions in `unary-ops.c`, `binary-ops.c`, `rope-ops.c`

#### P4: MoE decode partition (D7), knob `GGML_HEXAGON_MMID_SPLIT` (decode mode)
- **Partition:** `op_matmul_id` / `hvx_mv_id_*` (`matmul-ops.c:1414-1500`, `:4369-4387`) uses flattened units (active expert × 32-row chunk), dealt contiguously to NSPs and then to threads.
- **Why:** today a 512- or 704-row expert gives each NSP 4–6 chunks for 8 HVX threads.
- **Router chain:** REPL'd, from P3.
- **Prerequisite:** re-check the Qwen3.5-35B 4c cookie GARBAGE on current upstream; use Gemma-4-26B as the primary MoE model.
- **The M5 lesson applies:** D0 must first show idle threads or imbalance, not DDR stalls.

#### P5: Small-M (spec-decode verify) axis (D8), knob `GGML_HEXAGON_MM_AXIS` (0 token / 1 feat / 2 auto)
- **Option A (simpler, try first):** raise the HVX cutoff for mdev (`HTP_MM_HMX_MIN_NROWS`, used at `htp-kparams.cpp:643`) to 8–16 when `mdev_count > 1`. HVX is already FEAT-split.
- **Option B:** add a FEAT partition for HMX (`htp_kparams_solve_hmx_mm` `:676`, `hmx_mm_op_matmul` `:3685`).
- **Auto rule:** FEAT when `weight_bytes > M·K·4`.
- **Test:** PP bench at ubatch 8/16/32/64.

#### P6: Later / conditional
- **D1 descriptor cache:** only if P0 host time is above 5% of the token. Reuse the weihuan design idea, made to work with mdev.
- **D4 GEMV epilogues at decode:** HVX NX + GLU, ADD + RMS_NORM REPL.
- **D5 head-affine attention:** only when n_kv % N == 0.
- **D9 per-NSP GEMV:** 1c only.
- **D10 auto-tuning of the remaining knobs.**

**Default order:** P0 → P1 → P2 → P3 → P4 → P5 → P6. P0 results can reorder P1–P5. P1 is small and P2 has the largest structural gap, so they go first unless P0 contradicts them.

### R3. Verification (every phase; owner runs, Claude prepares commands)
- **Build:** `sh scripts/buid_in_docker.sh linux`, then check that the artifacts exist. Then run `ggml-hexagon-inspect.py --spills --swdiv --promotions`, comparing base vs change on the touched functions.
- **Correctness:**
  - `--test-ops <OP>` at CORES=1,2,3,4 with AB=0,1. Pass count unchanged, 0 new FAIL lines (the FA sinks noise is known).
  - P1/P3 change sync, so also run test-ops for MUL_MAT, RMS_NORM, ADD, GLU, ROPE, SET_ROWS, FLASH_ATTN_EXT.
- **Perf/quality:**
  - `CORES=1,3,4 PP_TOKENS=2048 DEPTHS=0,16384 REPS=5 AB_VAR=<knob> AB=0,1 --split row` on the affected models plus the llama control.
  - IQ, needle and cookie unchanged.
  - 4c and 3c TG ≥ off by more than the 4% noise; 1c within ±1%; PP not lower.
- **Smoke:** after each edit, a single-prompt `llama-completion` on llama, Qwen3.5-4B and Qwen3-VL-4B (memory rule) before handing over.
- **Commits:** one line, `--no-verify`, no Change-Id or co-author. No push without asking.

---

## 1. Goal and principles

**Goal:** 4-core decode (TG) scaling well above today's ~2.0x in row split. It must hold for deep
context, MoE models, special models (Gemma 4, Qwen3.5, Nemotron) and small batches (speculative
decoding verify, `-np`).

**Principles:** the same as Phase 1.
1. Change the Hexagon side. Change the Meta backend / `src/` only when necessary and approved.
2. Redundant execution of an op on all NSPs is acceptable when it is cheaper.
3. If a stage's best axis never depends on the scenario, hardcode it. If it does depend on the
   scenario, give it a knob. In the last stage, tune the knobs automatically.
4. Beat row split and stay robust.

**Scope:**
- **Primary:** `n_tokens == 1` (TG).
- **Secondary:** small batches, `n_tokens` 2–256. These come from spec-decode verify (the
  Nemotron SAGA requires the LiLiCorr drafter), parallel sequences, and the prefill tail.

**Workflow:** the same as Phase 1. Claude writes the code and pushes; the owner builds, runs the
device tests and pushes results (`logs/<ts>/`). Every change sits behind a knob that defaults off,
gets an A/B in one binary (knob off == upstream), and the default flips only after the A/B passes.

### Why decode is a different problem

| | prefill (Phase 1) | decode (Phase 2) |
|---|---|---|
| bound by | HMX compute, DDR for elementwise ops | **weight + KV bytes per token**, plus fixed per-op cost |
| matmul kernel | HMX, TOKEN split | HVX GEMV (`m <= HTP_MM_HMX_MIN_NROWS = 4`, `ggml-hexagon.cpp:5483`), **FEAT split** (32-row chunks, `htp/matmul-ops.c:1693`) |
| op time | 0.1–50 ms | **a few us to ~100 us**; a 2.5 us barrier is no longer noise |
| graph time | 180–1700 ms | ~10–60 ms per token |
| host time per graph | negligible | **a visible share**: the descriptors are re-encoded every token |
| collectives | none in row split | none in row split (allreduce is tensor-split only, `ggml-hexagon.cpp:9686`) |

Row split has no reduction step in decode either. Each GEMV writes a disjoint slice of output
rows to shared DDR, and the next op reads the whole vector after a barrier. Everything the 4 NSPs
lose therefore falls into four buckets: **sync** (barrier + flush), **SOLO ops** (NSP0 works, NSP1-3
wait), **imbalance** and **host time**.

---

## 2. What the data says (P2-0, from existing runs)

### Current row split, TG 4c vs 1c

TG is `llama-bench -p 0 -n 256` at depth `TG_DEPTH` (or `depth + PP_TOKENS` with `DEPTHS`).
Values are 1c → 4c t/s (x = 4c/1c). Sources are listed per row.

| model | TG depth ~1–2k | TG depth ~18k | source |
|---|---|---|---|
| llama-3.2-3b Q4_0 (8 KV heads) | 25.2 → 51.6 (**2.05**) | 11.2 → 21.4 (**1.92**) | 144105, 171354 |
| Qwen3.5-4B Q4_0 (4 KV, GDN) | 19.4 → 38.2 (**1.97**) | 15.6 → 33.5 (**2.15**) | 144105, 171354 |
| Gemma-4-E4B Q4_0 (2 KV), FA_SPLIT=0 | 17.7 → 32.9 (1.86) | 14.4 → 24.5 (**1.70**) | 223555 |
| Gemma-4-E4B, FA_SPLIT=1 (shipped M1) | 17.1 → 35.3 (2.07) | 14.9 → 29.6 (1.99) | 223555 |
| Gemma-4-E2B Q4_0 | 31.7 → 54.4 (**1.72**) | — | 104316 |
| gemma-2-2b Q4_0 | 26.1 → 46.1 (1.77) | — | 191941 |
| Gemma-4-12B QAT Q4_0 (FA_SPLIT=1) | 7.8 → 17.2 (2.19) | — | 104316 |
| Gemma-4-26B Q4_0 (MoE), FA_SPLIT=0 / 1 | 16.5 → 22.4 (**1.36**) / 25.9 (1.57) | — | 104316 |
| Qwen3.5-35B-A3B UD-Q4_K_M (MoE) | 15.0 → 24.1 (**1.61**) | 13.8 → 19.8 (**1.44**) | 181419 |

Noise: 1c TG moves by about 4% between identical configs (E4B 17.67 vs 17.05). Use `REPS=5`.

- **Dense models stop at ~2.0x.** Prefill on the same models reaches 3.0–3.7x.
- **Small models scale worst** (E2B, gemma-2-2b at ~1.7x). They have the most ops per weight byte,
  which points at a fixed per-op or per-token cost.
- **MoE scales worst of all** (1.36–1.61x, and lower at depth).
- **FA matters at depth for 2-KV-head models.** M1 lifted Gemma d18k from 1.70x to 1.99x and
  26B from 1.36x to 1.57x.

### Rough budget (llama-3.2-3b, d1k, estimate)

The model is 1.78 GiB, almost all of it read once per token.

| | t/s | ms/token | effective weight GB/s |
|---|---|---|---|
| 1c | 25.2 | 39.7 | ~48 (one NSP alone can stream ~80–95) |
| 4c | 51.6 | 19.4 | ~99 (the 4-NSP DDR cap is ~150–185) |
| 4c at a 170 GB/s cap | ~89 | ~11.2 | 170 |

**About 8 ms of each 19.4 ms 4c token is not weight streaming.** Candidate costs:
- Sync: ~600 ops × (2.5 us barrier + flush) ≈ 2–3 ms.
- SOLO ops.
- Imbalance.
- Host encode and submit.
- The completion round trip.

There is no decode profile yet, so D0 must attribute this before any optimization is ranked.
At 4c each NSP only needs ~25–40 GB/s, so per-NSP kernel efficiency (D9) matters less than in 1c.

### What the code does at decode (findings)

**F1 — GEMV is already FEAT-split, and the weights are split 4 ways.** HVX GEMV partitions output
rows in 32-row chunks (`htp/matmul-ops.c:1693`, NX at `:479`). One copy of the weights sits in DDR;
sub-sessions map the same fd (`clone_buffer`, `ggml-hexagon.cpp:4711`), and each NSP DMAs only its
tile range (`matmul-ops.c:497`).
- Every NSP DMAs and quantizes the **full** activation into its own VTCM (`matmul-ops.c:1935`,
  NX `:4686`). This is redundant but tiny at 1 token, and acceptable under principle 2.
- **The Phase 1 "FEAT for decode" item is already done for n_tokens ≤ 4.**

**F2 — small-M HMX splits TOKENS (spec-decode verify).** For `m > 4` the HMX path splits tokens
with chunk 1 (`matmul-ops.c:3115`, host solver `ggml-hexagon.cpp:5520`).
- With 8–16 tokens every NSP reads **all** weights: 4x the weight DDR traffic of a FEAT split.
- At small M the weight bytes are far larger than the activation bytes, which is the inverse of
  baseline Finding 3. FEAT is the right axis here.

**F3 — every op pays a 4-NSP barrier.** `proc_op_req` (`htp/main.c:1188`) does three things:
- flushes the dirty inputs (`:1214`);
- marks the **whole** dst dirty, although this NSP only wrote its slice (`:1230`);
- runs `htp_mdev_group_barrier` before every op (`:1232`). The barrier is an all-to-all spin over
  128B fence slots (`htp/htp-fence.h:33`).

Per batch there is a full cache flush/invalidate at start and end (`main.c:1288`, `:1345`).
There is no barrier-skip knob (M6 `MDEV_SYNC` was never implemented) and no REPL mode.

**F4 — 1-row ops run SOLO on NSP0.** The rule in `htp_tensor_mdev_partition`
(`htp/htp-tensor.h:98`) is: fewer chunks than NSPs means everything goes to NSP0. At 1 token:

| op | decode behaviour | where |
|---|---|---|
| RMS_NORM / RMS_NORM_MUL / NORM / L2 | 1 row → **SOLO** (per-head Q/K norm splits) | `htp/unary-ops.c:1658` |
| GLU (SWIGLU/GEGLU), f32 and f16 | **SOLO** | `htp/act-ops.c:737`, `:897` |
| ADD/MUL with broadcast (row path) | **SOLO** | `htp/binary-ops.c:1117` |
| ADD/MUL same shape (CHUNKED) | splits by elements | `htp/binary-ops.c:1047` |
| ROPE | Q splits by heads; K with n_kv < 4 → **SOLO** | `htp/rope-ops.c:722` |
| GET_ROWS (embedding) | **SOLO**, 1 thread | `htp/get-rows-ops.c:445` |
| SET_ROWS (KV-cache write) | **SOLO** | `htp/set-rows-ops.c:209` |
| ARGSORT / TOP_K (MoE router) | **SOLO** | `htp/argsort-ops.c:828` |
| CPY | 1D contiguous splits; row variant **SOLO** | `htp/cpy-ops.c:290` |
| SSM_CONV | splits by channels | `htp/ssm-conv.c:562` |
| GATED_DELTA_NET | splits by heads if H ≥ 4 | `htp/gated-delta-net-ops.c:2393` |

Each SOLO op costs its own runtime on NSP0, plus a barrier during which NSP1-3 do nothing.

**F5 — FA decode leaves NSPs and threads idle, and there is no split-KV.**
- Path choice at M=1 (`ggml-hexagon.cpp:5141`):
  - HMX if DK ≥ 256, or if S ≥ the crossover (512–2048).
  - Otherwise HVX with Br=1, Bc=64.
- **HMX** (`htp/flash-attn-ops.c:1902`): there is exactly 1 Q-block.
  - n_kv % 4 == 0: plain head split, all NSPs work.
  - **n_kv = 2: 2 teams × 2, and member 1 of each team returns** (`:1927`). Only NSP0 and NSP2 work.
  - n_kv = 1: NSP0 only.
- **HVX** (`htp/flash-attn-ops.c:2554`): with n_kv < N it splits q-rows, so two NSPs stream the same
  KV head. Within an NSP, threads split q-rows (`:2584`), so `G_local` falls to 1 and every thread
  DMAs the same K/V (`:314`). That can be up to G× redundant K/V traffic.
- No split-KV / flash-decoding / LSE combine exists anywhere. Every NSP and thread loops over all
  KV blocks.
- Why this matters at depth: at d18k, llama's F16 KV is ~75 MB per layer per token (2.1 GB per
  token), which is **more than the weights**. KV bytes, not weights, dominate deep-context decode.

**F6 — MoE decode is HVX MUL_MAT_ID with rows split inside each expert.** HMX is excluded for
`n_tokens <= 4` (`ggml-hexagon.cpp:5485`).
- `hvx_mv_id` (`matmul-ops.c:1360`) loops over all active experts. Each NSP takes a 32-row slice of
  each one (`:4433`), and threads round up to 32 rows (`:4451`).
- Small expert FFNs therefore give each NSP only a few chunks. Example: an expert with 512 rows gives
  128 rows per NSP, which is 4 thread-chunks for 6–8 HVX threads. The DMAs are short and threads sit
  idle.
- The expert/LPT splits (`GGML_HEXAGON_MMID_SPLIT`, moe-split `hmx_mmid_plan`) are HMX only and
  **never apply at decode**.
- The router chain (sigmoid/softmax → ARGSORT/TOP_K → GET_ROWS → SUM_ROWS → DIV) is all 1-row ops,
  so it is all SOLO with a barrier each (F4).

**F7 — host re-encodes the decode graph every token.**
- On a uid cache hit (`ggml-hexagon.cpp:8569`) only kparams and fusion tagging are skipped.
- Every node still goes through `enqueue_op` (`:4410`): clone_buffer per input × sub-session,
  `try_fuse` matching, `fit_op`, map inserts.
- The batch is rebuilt and memcpy'd once per NSP (`:4202`), then one `dspqueue_write` per NSP.
- `OPBATCH = 1280` (`:164`). A Gemma-4 or Nemotron decode graph (42 / 88 layers) may need **2
  batches**, which adds a second submit, a second full cache flush and an end-of-batch barrier.

---

## 3. Plan

| # | Item | Axis change? | Knob | Estimated 4c TG gain (estimate, pending D0) | Status |
|---|---|---|---|---|---|
| D0 | **Decode profiling.** Harness: `--hex-profile-tg` so the TG bench is profiled too (today only PP is). `mdev-profile-analyze.py --select decode` picks the last OPBATCH with `ne1 == 1` (today it always takes the last batch). Report host time per token (token time − DSP graph time), ops per graph, batches per graph, SOLO-op time, sync and imbalance. Baseline for llama-3.2-3b, Qwen3.5-4B, Gemma-4-E4B, Gemma-4-E2B, Qwen3.5-35B-A3B at d1k / d18k | — | — | prerequisite; ranks D1–D9 | **TODO (next)** |
| D1 | **Host: one batch per decode graph, plus a descriptor cache.** OPBATCH sized to the graph (or 2K, as in PR #30843). On a uid hit, reuse the encoded `htp_op_desc` / `htp_tensor` arrays per sub-session and patch only what changes per token (data pointers, KV view length, FA/ROPE params) | no | `GGML_HEXAGON_DESC_CACHE` | host ms/token (TBD by D0); most on small models (E2B, 2B) | planned |
| D2 | **Barrier elision for partition-affine chains.** The host flags an op `NOSYNC` when each NSP reads only what it wrote itself in the previous op: same partition and same unit size, e.g. GEMV slice → GLU / bias / scale on the same rows. The DSP skips the barrier and the flush; dirty ranges carry over to the next real barrier. Mark only this NSP's slice dirty, not the whole dst (F3) | no (sync only) | `GGML_HEXAGON_MDEV_SYNC` (the M6 name) | 3–8% on dense models (estimate: 2–3 ms of sync in 19 ms) | planned |
| D3 | **1-row ops off SOLO.** Split by columns in 128B lines, the way the CHUNKED binary path already works. RMS_NORM(+MUL): each NSP reads the whole row for the sum (redundant, principle 2) and writes its column slice. GLU, broadcast MUL/ADD, ROPE-K by (head, pair) units, SET_ROWS by columns. Ops too small to split go **REPL** (every NSP computes; NSP0 writes), so no NSP waits | **yes** (rows → columns) | `GGML_HEXAGON_DECODE_SPLIT` | with D2; mostly removes SOLO time on NSP0 | planned |
| D4 | **GEMV epilogue fusion at decode.** GLU into the gate/up `MUL_MAT_NX` writeback (the gate and up rows of a slice live on the same NSP, so no barrier is needed). Residual ADD into attn_out / ffn_down (extend `MUL_MAT_ADD`). ADD + RMS_NORM + MUL as one op. In decode, each fused op removes a full op + barrier. **Builds on fusion ticket F** (`ebateni/fusions`): F1 GLU epilogue (`8192`) is **HMX only**, so D4 adds the HVX GEMV / `hvx_mv_id_nx` epilogue. F2 post-norm residual (`16384`) is row-block only, which is 1 row → SOLO at decode until D3 | no | F1/F2 bits extended to HVX; new fusions from `32768` | −2 to −4 ops per layer | planned; after F builds and passes |
| D5 | **Head-affine attention block.** Align the QKV GEMV row chunks to KV-head groups, so that each NSP's Q/K/V slice → q/k-norm → ROPE → SET_ROWS → FA covers the **same** heads with no barrier until attn_out. One barrier per attention block instead of ~6–8. This is the adaptive planner's "attention on head" at decode, inside row split | **yes** (FEAT chunks → head-aligned) | part of `MDEV_SYNC` (level 2) | D2-class gain on the attention half of the layer | planned (after D2) |
| D6 | **Split-KV FA (flash-decoding) across NSPs and threads.** For n_kv < N (Gemma, Qwen3.5 attention, Nemotron: 2 KV heads) and deep context: each team member takes a KV-position range and writes (O, m, l). A combine step folds the partials (in the next op, or REPL'd by the attn_out consumer). HVX FA: assign threads by KV head and split KV blocks within a head, so the G query heads share one K/V stream (removes the up-to-G× K/V re-read, F5) | **yes** (KV position) | `GGML_HEXAGON_FA_SPLIT=3` | Gemma d18k: the 2 idle NSPs come back; dense d18k: KV bytes ÷ G on HVX | planned |
| D7 | **MoE decode.** HVX `MUL_MAT_ID` with a flattened partition: units = (active expert × 32-row chunk), dealt contiguously across NSPs and then threads, so every NSP gets the same bytes and long DMA runs regardless of expert size. Router chain fused into one op (sigmoid/softmax + top-k + gather + normalize), or REPL'd. Shared expert overlapped with the routed experts in one batch, with no barrier between them | **yes** | `GGML_HEXAGON_MMID_SPLIT` decode mode (moe-split branch) | MoE 1.36–1.61x → toward the dense ~2x+ (estimate) | planned. The prefill M5 lesson (deferred 2026-10-25): the MoE loss was summed-work inflation from memory stalls, not imbalance. So D0 must first show whether decode MoE loses to imbalance or idle threads (D7 helps) or to DDR stalls (D7 does not) |
| D8 | **Small-M matmul axis.** For 4 < M ≤ threshold, the HMX matmul splits output columns (FEAT) instead of tokens: each NSP streams 1/N of the weights. Auto rule from bytes: FEAT when `weight_bytes > M × K × 4` (activation f32 bytes). Applies to MUL_MAT, MUL_MAT_NX and MUL_MAT_ID with HMX | **yes** (token → feat) | `GGML_HEXAGON_MM_AXIS` 0 = token, 1 = feat, 2 = auto | spec-decode verify / ub 8–64: up to 4x less weight traffic | planned; key for the Nemotron spec-decode KPI |
| D9 | **Per-NSP GEMV efficiency.** 1c streams ~48 GB/s against an ~80–95 GB/s single-NSP ceiling. Check prefetch depth (`max_prefetch = 16`, `ggml-hexagon.cpp:5635`), thread count, and the DMA tile size. This sets the 4c ceiling once sync and SOLO are gone | no | — | investigate after D0 | later |
| D10 | Automatic tuning of whatever knobs remain scenario-dependent (as M7) | picks axes | `auto` | — | last |

Order:
1. D0.
2. D1, D2, D3: sync and host costs, which help every model.
3. D6 and D7: FA and MoE, the worst-scaling cases.
4. D8: spec decode.
5. D4, D5, D9.
6. D10.

**Dropped / out of scope for decode:**
- Tensor-split collectives and `GGML_META_COMM_ISOLATION`. Row split has no collectives to optimize,
  and tensor TG is below row (`adaptive-axis-planner.md`).
- Sequence split.
- Weight replication: decode is weight-bandwidth-bound, so a replica only adds bytes.

**Overlap with upstream PR #30843:**
- D1 can take its OPBATCH 2K default.
- D4 builds on fusion ticket F (`ebateni/fusions`, base contains #30843).
- Its GLU, RMS_NORM_SCALE and BINARY_NX fusions are still 1-row → SOLO at decode. They cut ops,
  but they do not use the other NSPs until D3.

**Nemotron (nemotron_h_moe), once enablement lands:**
- 2 KV heads, so D6 applies.
- MoE top-9 of ~368 latent experts, so D7 applies.
- Mamba2: SSM_SCAN is not in the backend yet; its partition (heads) must not go SOLO at decode.
- 88 layers: D1 (2 batches) and D2 (op count) apply.
- Spec-decode verify: D8 applies.

### Hardcode vs knob (current view)

| Stage | Decision |
|---|---|
| Dense GEMV (M ≤ 4) | hardcode FEAT (upstream, already) |
| Small-M matmul (4 < M ≤ ~256) | knob (D8) → auto by bytes |
| 1-row elementwise / norm / GLU / ROPE-K / SET_ROWS | hardcode column split or REPL (D3), once A/B passes |
| Barrier per op | knob (D2): 0 = upstream, 1 = affine chains, 2 = + head-affine attention block (D5) |
| FA, `n_kv % N == 0`, shallow context | hardcode KV-head split (upstream) |
| FA, `n_kv < N` or deep context | knob (D6), split-KV |
| MUL_MAT_ID at decode | knob (D7) |
| GATED_DELTA_NET / SSM_CONV | hardcode upstream (they split) |

---

## 4. Test runs (owner runs; commands are for the current HEAD)

Run from the `ebateni/adaptive-split` checkout without `REPO=`. TG uses `-n 256`. `DEPTHS=0,16384`
with `PP_TOKENS=2048` gives TG depths 2048 and 18432. Always use `REPS=5` (1c noise is ~4%).

```bash
# D0  decode profile (needs the harness --hex-profile-tg change; PROFILE=3 for FENCE/L2FLUSH)
ADB_SERIAL=<serial> CORES=1,4 UBATCH=1024 PP_TOKENS=2048 DEPTHS=0,16384 REPS=1 \
  MODELS="llama-3.2-3b-instruct-q4_0:4 Qwen3.5-4B-Q4:4 gemma-4-E4B_q4_0-it:4 gemma-4-E2B_q4_0-it:4 Qwen3.5-35B-A3B-UD-Q4_K_M:4" \
  ./logs/llama.cpp-build-and-test.sh --no-build --only-perf --split row --hex-profile-tg 3 --push-results

# T1  correctness for a knob: ops touched by it, 1/2/4 cores, knob off/on
ADB_SERIAL=<serial> CORES=1,2,4 AB_VAR=<knob> AB=0,1 \
  ./logs/llama.cpp-build-and-test.sh --test-ops <OP> --push-results

# T2  TG A/B, affected + control models
ADB_SERIAL=<serial> CORES=1,4 UBATCH=1024 PP_TOKENS=2048 DEPTHS=0,16384 REPS=5 \
  AB_VAR=<knob> AB=0,1 \
  MODELS="llama-3.2-3b-instruct-q4_0:4 Qwen3.5-4B-Q4:4 gemma-4-E4B_q4_0-it:4 gemma-4-E2B_q4_0-it:4" \
  ./logs/llama.cpp-build-and-test.sh --no-build --split row --push-results

# T3  MoE (D7)
ADB_SERIAL=<serial> CORES=1,4 UBATCH=1024 PP_TOKENS=2048 DEPTHS=0,16384 REPS=5 \
  AB_VAR=GGML_HEXAGON_MMID_SPLIT AB=<off>,<decode> \
  MODELS="Qwen3.5-35B-A3B-UD-Q4_K_M:4 gemma-4-26B_q4_0-it:4" \
  ./logs/llama.cpp-build-and-test.sh --no-build --split row --push-results

# T4  small-M (D8): the PP bench at small ubatches stands in for the spec-decode verify batch
ADB_SERIAL=<serial> CORES=1,4 UBATCH=8,16,32,64 PP_TOKENS=256 DEPTHS=0,4096 REPS=5 \
  AB_VAR=GGML_HEXAGON_MM_AXIS AB=0,2 \
  MODELS="llama-3.2-3b-instruct-q4_0:4 Qwen3.5-4B-Q4:4 gemma-4-E4B_q4_0-it:4" \
  ./logs/llama.cpp-build-and-test.sh --no-build --split row --push-results
```

**Pass criteria (every item):**
- test-ops pass count unchanged, zero FAIL lines.
- Needle, cookie and IQ unchanged.
- 4c TG ≥ knob-off at every depth, by more than the 4% noise to count as a gain.
- PP not lower than knob-off.
- 1c unchanged (±1%).

---

## 5. Results

### P0 (2026-11-05, `logs/p0-20261105-181603`, binaries `5a9b83120`, device 1b531bdd, row split, ub 1024, TG at depth 1k / 16k)

The decode profile is from `GGML_HEXAGON_PROFILE` on the TG bench (`--hex-profile-tg`). ms is the median DSP graph time per token across 31 tokens. Profiling inflates absolute times, so read the ratios. Analysis is in `decode-analysis.txt`.

| model | TG depth | 1c ms | 3c ms (x) | 4c ms (x) | FA ms 1c / 3c / 4c | FA max/mean 3c / 4c | 4c barrier % | 4c imbalance % | host gap ms 1c / 4c |
|---|---|---|---|---|---|---|---|---|---|
| llama-3.2-3b | 1k | 40.6 | 23.3 (1.74x) | 21.8 (1.86x) | 5.0 / 3.8 / 3.4 | 1.04 / 1.03 | 3 | 6 | 2.9 / 2.2 |
| llama-3.2-3b | 16k | 89.8 | 55.6 (1.62x) | 49.4 (1.82x) | 54.1 / 37.4 / 29.8 | 1.07 / 1.03 | 1 | 6 | 13.2 / 20.4 |
| Qwen3-4B | 1k | 57.1 | 34.9 (1.64x) | 28.5 (2.00x) | 12.2 / 11.5 / 5.7 | 2.80 / 1.03 | 3 | 8 | 3.5 / 2.7 |
| Qwen3-4B | 16k | 126.8 | 120.6 (1.05x) | 69.5 (1.82x) | 83.4 / 97.1 / 44.9 | 2.98 / 1.01 | 1 | 4 | 3.1 / 1.0 |
| Phi-3.5-mini | 1k | 67.4 | 49.3 (1.37x) | 36.4 (1.85x) | 29.0 / 28.9 / 16.0 | 2.93 / 1.02 | 2 | 6 | 4.8 / 4.5 |
| Phi-3.5-mini | 16k | 261.4 | 384.7 (0.68x) | 428.7 (0.61x) | 221.3 / 361.3 / 404.8 | 2.99 / 1.02 | 0 | 2 | 2.2 / 1.1 |
| Qwen3.5-4B | 1k | 52.9 | 29.8 (1.78x) | 27.7 (1.91x) | 2.1 / 2.3 / 1.1 | 2.76 / 1.02 | 4 | 8 | 3.3 / 3.0 |
| Qwen3.5-4B | 16k | 61.5 | 38.7 (1.59x) | 30.7 (2.00x) | 12.2 / 12.2 / 3.9 | 2.96 / 1.03 | 4 | 8 | 3.3 / 2.1 |
| Gemma-4-E2B | 1k | 29.4 | 18.6 (1.58x) | 18.7 (1.57x) | 1.9 / 1.9 / 2.0 | 2.60 / 3.23 | 6 | 18 | 2.9 / 2.1 |
| Gemma-4-E2B | 16k | 35.6 | 23.1 (1.54x) | 23.6 (1.51x) | 7.2 / 7.0 / 7.0 | 2.87 / 3.75 | 5 | 30 | 2.9 / 1.7 |
| Gemma-4-E4B | 1k | 56.6 | 30.8 (1.84x) | 30.9 (1.83x) | 4.1 / 4.1 / 2.5 | 2.72 / 1.87 | 5 | 12 | 3.7 / 1.7 |
| Gemma-4-E4B | 16k | 66.3 | 40.3 (1.64x) | 33.0 (2.01x) | 13.7 / 13.0 / 7.0 | 2.91 / 1.98 | 5 | 17 | 4.9 / 3.3 |
| Gemma-4-26B | 1k | 58.0 | 46.4 (1.25x) | 39.5 (1.47x) | 6.2 / 14.0 / 7.2 | 2.85 / 1.07 | 5 | 10 | 5.4 / 2.8 |
| Gemma-4-26B | 16k | 66.3 | 55.6 (1.19x) | 43.0 (1.54x) | 13.4 / 20.2 / 11.1 | 2.90 / 1.30 | 5 | 14 | 4.5 / 4.2 |
| Qwen3.5-35B-A3B | 1k | 58.8 | 38.4 (1.53x) | 38.1 (1.54x) | 1.3 / – / – | – / – | 0 | 0 | 0.6 / -1.7 |
| Qwen3.5-35B-A3B | 16k | 68.4 | NA (OOM) | NA (OOM) | 9.1 / – / – | – / – | – | – | 0.6 / – |

- Qwen3.5-35B 3c/4c at 16k: kernel OOM under profiling (`prof-moe/reboots.log`).
- Qwen3.5-35B has no FENCE/L2FLUSH events in its traces, so its sync split is n/a.

**Findings**

- **N1 confirmed; it is the largest fixable loss.**
  - At 3c, FA is SOLO (max/mean ≈ 3) on every HMX-path model; llama (HVX q-row split) is the exception.
  - At 4c, FA is SOLO on Gemma-E2B (1 KV head) and runs on 2 of 4 NSPs on Gemma-E4B.
  - Cost in FA imbalance per token:

    | Model, config | ms lost | share of token |
    |---|---|---|
    | Phi 3c 1k | 18.8 | 38% |
    | Qwen3-4B 3c 16k | 64 | 53% |
    | Qwen3-4B 3c 1k | 7.1 | – |
    | Gemma-26B 3c | 9–13 | – |
    | Gemma-E4B 3c | 2.4–8.4 | – |
    | Gemma-E2B 3c/4c | 1.1–5 | – |

  - The FA_SELECT=1 A/B (HVX FA at decode) agrees: Qwen3-4B 3c 16k 14.0 vs 8.3 t/s; Phi 3c 1k 40.1 vs 21.0. It also costs PP 6–40x, and Gemma 4c 16k loses TG (E2B 34.9 vs 45.2).
- **N2 not supported.**
  - L2FLUSH is 0.1–0.5 ms per token (≤ 1%) on every model. Depth makes no difference, and neither does 1c vs Nc.
  - The whole-KV dirty mark does not trigger costly full flushes in this build.
- **Barrier cost is 1.0–1.6 µs per op**: 0.5–1.9 ms per token, or 1–6% of the 4c token. This is the P3 budget.
- **GEMV is balanced but DDR-bound.**
  - max/mean is 1.01–1.03, yet MUL_MAT scales only 2.3–2.6x at 4c. Example: Phi ffn_up 13.9 → 5.3 ms.
  - Gemma-26B MUL_MAT_ID also balances (1.02–1.03) and scales 2.25–2.4x, the same as dense GEMV. The MoE partition (P4) would gain nothing on 26B.
- **Phi 16k is a separate failure.**
  - At 4c, FA is balanced (1.02), yet each NSP takes 405 ms for a quarter of the heads, against 221 ms for all heads at 1c.
  - At 3c, the SOLO NSP takes 361 ms for all heads, also above 1c.
  - The graph needs 3 batches per token (1 elsewhere). The KV is ~6.5 GB.
  - Unprofiled TG for the same config flips between processes: 4c 16k 2.2 vs 11.0 t/s; 1c 2.5 vs 3.8.
  - Qwen3-4B 4c 16k flips as well (9.6–21.7 t/s).
  - The cause sits in the memory system (buffer mapping/TLB, placement). Fix this before trusting single-shot A/Bs on these models.
- **Host gap is 1–5 ms per token in general, except llama 16k (13–20 ms).** Profiling inflates the gap, so D1 is decided from unprofiled runs.
- **SSM ops get slower at Nc** (Qwen3.5-35B 4c: SSM_CONV 0.34 → 1.43 ms, attn RMS_NORM 0.27 → 1.05 ms). This is small, but an outlier to check.
- **Other knobs:**
  - OPPOLL: neutral beyond the noise.
  - FA_SPLIT=0: costs PP (llama 4c 5475 → 3728). TG is neutral apart from E4B 4c 16k (26.3 vs 31.5).
  - Tensor split beats row at 3c (Phi 32.2 vs 18.9, Qwen3-4B 16k 17.6 vs 9.4), which matches N1. At 4c, row ≥ tensor.

**Target is 2c and 4c (2026-11-06); 3c is out of scope.**
- N1 at 2c (`teams = gcd(n_kv, 2)`) idles an NSP only on Gemma-E2B (1 KV head). Every other model has an even n_kv or takes the HVX path.
- At 4c, N1 hits Gemma-E2B (1 of 4 busy), Gemma-E4B (2 of 4) and Gemma-26B at 16k (max/mean 1.30).
- 4c FA imbalance (from the table above):

  | Model | 1k | 16k |
  |---|---|---|
  | Gemma-E2B | 1.3 ms (7%) | 5.1 ms (21%) |
  | Gemma-E4B | 1.1 ms (3%) | 3.3 ms (10%) |
  | Gemma-26B | – | 2.5 ms (6%) |
  | Others | ~0 | ~0 |

- 2c has not been profiled yet. Re-run P0 with `CORES=1,2,4` (now the default).
- Use 2c GEMV scaling to tell bandwidth from partition loss: ≈2x at 2c but 2.4x at 4c means a DDR ceiling.

**Re-ranked phases for 2c/4c**

1. **P0b slow mode + bimodality.** Largest 4c loss: Phi 16k is at 0.61x, and Qwen3-4B 16k flips between 9.6 and 21.7 t/s.
2. **P2 split-KV FA.** Gemma only: E2B at 2c/4c, E4B at 4c, 26B 16k at 4c.
3. **P3 barrier elision + REPL.** 1–6% of the 4c token.
4. P1, P5, P4 and D1 keep their order from the list below.

**Re-ranked phases (by measured ms, 3c included; superseded by the 2c/4c ranking above)**

1. **P2 split-KV FA (N1).** Largest loss at 3c on every non-llama model, and at 4c on Gemma-E2B/E4B.
2. **P0b: Phi/Qwen3-4B depth slow mode + cross-process bimodality.** Blocks reliable A/Bs on those models. Run repeated processes, compare batches/buffer mapping and MBUF, and check whether FA per-NSP throughput drops with session count.
3. **P3 barrier elision + REPL.** 1–6% of the 4c token.
4. **P1 dirty tracking (N2).** Moved down: flush is ≤ 1%.
5. **P5 small-M axis.** Unchanged; not covered by P0.
6. **P4 MoE decode partition.** Moved down: 26B MMID is balanced and DDR-bound. 35B needs traces with sync events first.
7. **P6 / D1.** Only if unprofiled host time is > 5% (llama 16k is a candidate).

---

## 6. Open issues

- **No decode profile exists.** All earlier profiles are PP-only (`-n 0`). This blocks the ranking
  of D1–D9, so the gains in §3 are estimates.
- **M6 (`MDEV_SYNC`) was never implemented** and the OPBATCH 2K default is not in this tree (it is
  in PR #30843). D1 and D2 start from scratch.
- **Qwen3.5-35B-A3B quality:** IQ 0/10 and cookie ERR in `20261018-213025`. 4c cookie is GARBAGE
  even with `MMID_SPLIT=0` (pre-existing, M5 notes). Must be fixed before D7 can be judged on
  quality.
- **Qwen3.5-35B 4c is killed under profile 3** (`HTP_OP_MEMORY_OVERCLAIM`, M5). Use profile 1 for
  the MoE part of D0.
- **Gemma-4-12B QAT returns garbage** (from Phase 1). Its numbers are perf-only.
- **MoE 4c host OOM** at ub1024 / d16k (from Phase 1). T3 may hit it during the PP part of the run.
- **Build drift:** llama d2048 1c TG went from 23.48 to 22.73 between `75360014b3` and `96ed45522`.
  Re-baseline at D0 on the current HEAD.
- **Nemotron** joins the model set once the enablement epics land (SSM_SCAN, IQ2_XXS / NVFP4).

---

## 7. Work log

- **2026-10-30** — Plan created from a code reading of `ebateni/adaptive-split` (F1–F7) and the
  TG numbers in runs `20261015-144105` … `20261021-104316`. Next: D0 (harness `--hex-profile-tg`
  plus the analyzer decode selector).
- 2026-11-05: rebased the plan on upstream/master `3f8af15a76` (§0). New branch `ebateni/decode-split`. P0 tooling: harness `--hex-profile-tg N` (+`TG_PROF_N`, default 32 tokens), `mdev-profile-analyze.py --select decode`.
