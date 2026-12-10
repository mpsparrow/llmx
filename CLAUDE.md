# CLAUDE.md: the mi50-qwen4 fork

Read `AGENTS.md` (upstream's guide to llmx itself) too. This file is the fork's own knowledge: running **Qwen4-35B-A3B** as
fast as possible on **one AMD MI50 32 GB (gfx906)**, everything measured so far, and how to keep working on it. Details and
the full record of experiments: `tools/mi50/README.md`.

## Where things are

- **Repo**: `the fork's Forgejo remote` (local `~/Repos/llmx`), a Forgejo fork of the user's mirror
  `a Forgejo mirror of upstream` of `github.com/mxxm-t/llmx` (the old `llmx-gfx906` is archived). Branches:
  `main` = upstream untouched, `mi50-qwen4` = ours (merges of upstream, never rebased). Local remotes: `origin` = the fork,
  `upstream` = the mirror (push disabled). `tools/mi50/sync-upstream.sh` updates `main` and merges it into `mi50-qwen4`; then build
  and run the gates before pushing. The user pushes (no credentials on the workstation).
- **Production**: the user's home-lab repo (`~/Repos/home-lab-config`, VM clone `/home/user/home-lab-config`), `docker/llmx`:
  `build-image.sh` compiles this branch (`/home/user/llmx/src`, `build-release`) with ROCm 7.2.1's compiler over the official
  `ghcr.io/mxxm-t/llmx:nightly-rocm10` runtime image as `llmx-mi50:local`; `docker compose up -d` serves `:11435` for Open WebUI
  with `--dtype int8 --lookup-storage file --drafter embedded --draft-max 3`, `LLMX_DRAFT_VOCAB=65536`, host and disk prefix
  caches. Its README holds the benchmark tables. The llama.cpp port in `docker/llama-cpp` is the backup.
- **Test VM**: `<test-vm>` (user `user`; ask the user for the password), Ubuntu, 46 GB RAM, 10 CPUs, the MI50 passed through.
  Working dir `/home/user/llmx`: `src/` is an rsync copy of this repo (not a git checkout; `tools/mi50/vm/sync.sh` from the
  workstation with `SSHPASS` set), build dirs `src/build76` (the 2026-12-07 overnight build), `src/buildp7` (the 2026-12-07
  morning production binary), `src/buildprod` (2026-12-06), `src/build72`-`75` (overnight steps); `hc/` harness builds; `prof/` traces. Models: `/home/user/models/llmx` (prepared files: shard 1 with
  the hc matrices split, shard 2 the engram table), `/home/user/models/gguf` (Unsloth originals). Benchmark clients in
  `/home/user/bench` (`llmxbench.py`, `longctx2.py`).
- **Scripts** (`tools/mi50/vm/`, copies of the VM's): `build.sh <dir>`, `run.sh <dir> args` (`LLMX_ENV`, `LLMX_ENV2`), `tg.sh`,
  `ppl.sh`, `spec.sh` (`DM`), `gen.sh`, `serve.sh`, `validate.sh`, `prof.sh` (`P`, `KV`), `profgen.sh`, `profserve.sh`, `hc.sh`,
  `full.sh`, `ppl_prompt.sh` (prompt-path perplexity), `ab.sh` (interleaved A/B with medians), `cap.sh` (KV capacity at
  production's flags), `final.sh` (gates + served comparison), `res.sh` (registers / scratch / LDS of a built module's kernels);
  `tools/mi50/tilebench.cpp` times a prompt tile from a built module. Trace analysis: `tools/mi50/{kstat,segs,gaps,kdiff,bursts}.py`, `attn.sh`.

## Hardware facts

- MI50: 60 CUs, wave64, HBM2 at 1000 MHz (~1 TB/s peak, ~730-870 GB/s reachable reads), 4 MB L2, LDS 64 KB a CU. Shader clock
  1800 MHz under decode (dips to 1556), **power-capped at 178 W** (the board's maximum cap; cannot be raised). Forcing the
  `high` performance level changes nothing. Short harness kernels run at idle clocks (~0.9 GHz): harness times of latency-bound
  kernels understate their in-model speed.
- **Production samples**: Open WebUI sends no temperature for qwen4, so requests run at llmx's defaults (0.8, top-k 40, top-p
  0.95); drafts are kept with probability p(draft) (llmx's sample-and-compare equals Ruby's sampled MTP). Greedy benches overstate
  drafting gains.
- **Build defaults trap**: an opt-in switch added after a build started is not in that build (build95 / build96 ran the slow
  `LLMX_RBMOE` kernels by default; their 87 / 107 tok/s tg128 looked like a machine fault). Check a build's source before blaming the VM.
- **Decode speed is bimodal from process to process** (~112 vs ~121 tok/s tg128, stable within a process; every kernel 4-15% slower).
  Not fclk / mclk: under `high` slow runs show fclk at its top level during decode, and entering `manual` mode (with or without pinned
  fclk / mclk) makes the slow mode near certain, so production stays at `high` (2026-12-09, `vm/pmode.sh`). CPU pinning and the
  COMPUTE power profile have no effect. A/B decode only by profile per kernel with the mode factor divided out (`vm/cmp_prof.py`) or by
  interleaved repeats (`ab.sh`) compared within a mode. Decode is power-limited: SCLK 1650-1690 MHz at the 178 W cap.
- `s_memrealtime` ticks at **25 MHz** here (40 ns), not 100.
- Unaligned dword / dwordx2 global loads work on gfx906 (ROCm's unaligned mode): a 2-byte aligned block format needs no 16-bit loads.
- A wave's loads return in issue order; `__syncthreads` waits for all of them (`lds_sync` waits for LDS only).
- HIP's second launch bound is **minimum waves per SIMD**, not blocks per CU (`(64, 8)` forced 32 registers and a 7x slowdown).
- 256 registers = one wave a SIMD; bounding a kernel below its real need spills to scratch (worse).
- A pointer to a register variable, or a non-inlined device function, puts state in scratch: check `ScratchSize` / `private_segment_fixed_size`.
- A grid-barrier kernel launched with more blocks than are resident hangs the GPU: run harnesses under `timeout`.
- Kernel code (8-44 KB straight-line) is pushed out of L2 by a call's weights between calls; reading it into L2 at the kernel's
  start (`GPU_CODE_PREFETCH_TO`) saves 0.2-1 us a call. Straight-line code per se is cheap (29 KB costs ~2 us over a loop).
- One wave reading one 4352-byte row reaches only ~200 GB/s (row starts meet the same channels); two waves a row ~730.

## The model (Qwen4-35B-A3B, `qwen4exp`, Unsloth UD-Q4_K_XL)

40 layers: 30 GDN (gated delta rule: 32 V heads, 128x128 F32 state a head = 2 MB a layer, conv of 4 taps) and 10 attention
(QSA sparse attention, 16 heads over 2 KV heads, head dim 256). Hyper-connections: 4 streams x 2048, low rank 256 (an hc entry
before attention and before the FFN of every layer, 78 a token). MoE: 256 experts, top-8, ff 512, a shared expert; routed
gate/up Q4_K or Q5_K, down Q6_K or Q5_K; F32 router. Dense projections Q8_0. Output head Q6_K, 248320 rows x 2048 (417 MB).
An MTP block (blk.40) drafts. A PLE / engram n-gram lookup table (Q8_0, **20.7 GB**, in host memory via `--lookup-storage
file`): the host hashes each token's history to fetch rows, so **every token needs a host round trip** (~180 us); passes can
never be fed on the device (`Model::feeds()` refuses lookup layers). `prepare-model.sh` (home-lab) splits the merged
`hc_*_down_inject` into Q8_0 down + F32 inject (+16% decode) and repacks the engram table as shard 2.

## Gates (every engine change)

1. **Decode-path perplexity**: `ppl.sh <dir>` (4 x 1024 tokens, `--per-token`): 5.598 official, 5.605-5.609 ours. Any change of
   summation order moves it ~0.01-0.02 (top-8 routing is discrete: a last-bit change of a near-tie score picks another expert),
   so the band is **5.61 +- 0.02**; check a suspicious shift row by row (printf the old and new value in a debug build).
2. **Drafting identity**: `DM=3 spec.sh` and `DM=5` (greedy text identical with the drafter off and on). This holds only if a
   row's arithmetic is the same at every row count: llmx's row builds give a 1-row and an N-row launch the same bits per row,
   and every fork kernel keeps that (the head per 4 columns, the router to 16 rows, the hc entry 1 or 4 rows with shared order).
3. **Speed**: `tg.sh` (pp512 / tg128), `gen.sh` (deterministic drafted greedy, same acceptance across a build's variants; not
   across builds whose numerics differ), `attn.sh` (attention grows with generated tokens to a ceiling at ~250: short benches
   hide it), `full.sh` (served: prose / code / 12.7k prompt / 50k / 107k, three builds). Serving client numbers are noisy
   (acceptance varies); the server's own `request:` log line is truth. Kernel times: rocprofv3 (`prof.sh`, `profgen.sh`,
   `profserve.sh`), never `--profile`.
4. **Prompt path** (any prefill change; prompt bits may differ from decode's): `ppl_prompt.sh <dir> 4096 2` 4.731 and
   `ppl_prompt.sh <dir> 8192 1` 3.944 on the 12-07 binary; a change of summation order moves them ~0.005-0.03.
5. **Tool calls** through Open WebUI (or `/v1/chat/completions` with `tools`, thinking off / high / xhigh).

Harness rule: time the engine's own kernel from its built module (`build*/generated/rocm/int16dot.hipfb`, `f32.hipfb`) and
compile candidates with the engine's flags (`-DLLMX_DOT16` for the dot module) or comparisons are meaningless.

## Where the time goes (2026-12-07 morning build, plain decode 119 tok/s = ~8.4 ms a token)

hc entry 1.38 ms (78 x 17.7 us), dense Q8_0 1.9 (input projections at the read ceiling ~830 GB/s; 4096-wide output rows 12.9 us
in isolation, at their ceiling), MoE step 2.2 (gate/up ~29-32 us, down 20-30 us a layer: ~260-370 GB/s, each one block-round
dependency chain), head 0.6, router 0.55, GDN step 0.46 (15.5 us a layer, 32 blocks), attention 0.2-0.57 (grows with the reply),
host gap 0.18. A drafted cycle (draft 3): verify pass ~17 ms (hc4 3.6, Q8_0 2.7, MoE 6.0 since 4 rows touch up to 32 experts,
GDN 1.07, head 0.7), 3 draft steps ~0.9 ms each, rerun after a partial accept ~0.45 ms, ~112 saved-input copies ~0.38 ms. A
4-row verify costs ~2x a plain pass, so drafts pay only above ~1.3 kept a cycle; the server prices passes and picks each
cycle's depth (`spec::draft_depths`), so `--draft-max` is a cap (`llmx generate` uses a simpler rule and drafts at a loss on prose).

## What the fork changed (each with its off switch)

| Change | Gain |
|---|---|
| hc entry on 1024-wide K groups (upstream needed 1280) | the fused inject + mix runs for Qwen4: 100.3 -> 106.3 tok/s |
| `llmx_hcx_entry` / `hcx_entry4` (`kernels/mi50_hcx.h`; `LLMX_NO_HCX`): coalesced loads via LDS, resident grid, one grid barrier, chunk-last mix | 24.6 -> 16 us at 1 row; ~113.7 tok/s |
| draft head on the first `LLMX_DRAFT_VOCAB` rows (65536) | a draft step's head 781 -> 160 us |
| `llmx_rtx_route` up to 16 rows (`LLMX_NO_RTX`) | router weights read once a window; identity at any `--draft-max` |
| `llmx_q6_k_head1/2/4` (`kernels/mi50_q6head.h`; `LLMX_NO_Q6HEAD`): 3 x 8-byte loads a lane, twin in registers, 4 rows a wave | head ~1 ms -> 600 us, verify head 1437 -> 712 us; 114.4 -> 117.6 |
| decode sparse attention on 64-id splits (calls of <= 16 rows) | 56 -> 27 us a layer at the ceiling (+11 us merge) |
| hcx and MoE step kernels read their code into L2 first | 117.3 -> 119.2 |
| `llmx_gated_delta_rule_short_v4` (GDN rerun, 4 columns a lane; `LLMX_NO_GDR4`) | 30 -> 22 us a layer; drafted code +5% |
| a rerun's convs as one launch (`unordered` stretches; `LLMX_NO_RERUN_BATCH`) | rerun wall -26% |
| upstream `gate/stack175` merged (dense causal tile for prompt rows, staged rows, Q4_K hand tile, ...) | pp512 1504 -> ~1600 |
| scratch planner: Qwen4's dense-attention partials not reserved (its MTP block is QSA) | KV capacity at ubatch 512 224192 -> 262144, at 1024 172608 -> 245760, 1536 229376 |
| prompt GDN at 16 columns a block, contiguous K runs (`llmx_gated_delta_rule_p16`; `LLMX_NO_GDR_P16`) | ~900 -> 790 us a layer at 512 rows; pp512 +2.5% |
| prompt indexer scores, 8 lanes a group (`llmx_kv_index_scores_p`; `LLMX_NO_SCORES_P`; `scores16`, the same bits as the per-row kernel, behind it) | 64k prompt 1206 -> 1307 tok/s |
| prompt sparse attention 8 heads a block, a wave a slot, base-2 softmax (`llmx_sparse_attention_vec256_g8w`; `LLMX_NO_G8W`) | 32k prompt 1139 -> 1185 |
| `_g4`: ids staged in LDS, next K/V ahead, 2 waves a SIMD (same bits) | 32k prompt 1105 -> 1139 |
| indexer selection 64 rows a call (`LLMX_SELECT_ROWS`) | +1% at 32k |
| F32 / BF16 prompt products on the wide F32 tile (`llmx_bf16_wide_tile`; `LLMX_NO_WIDE_PROMPT`) | BF16 indexer projections 1690 -> 800 us a 1536-row call |
| `qsa_prep` (q/k/indexer-q norm-ropes + KV write, one launch; `LLMX_NO_QSA_PREP`), gated sparse merge (`LLMX_NO_GATED_MERGE`) | decode +1.1%, +0.6% |
| online-softmax rescale skipped below the running max (`attention_vec`, `sparse_vec_grouped`; same bits) | - |
| production at `--ubatch 1536` (229k context, more than the old 224k) | 64k prompt +9% over 512 |
| upstream land-20261208 merged (branch `merge-test-1208`: score tile, gated-delta spills, hc stream-first, route j4, ...) | level; `LLMX_NO_SCORES_TILE` keeps the fork's prompt score kernels (+1% at 50k-107k) |
| `llmx_kv_index_select1k` (one launch, 1024 threads a row, ballot-merged histogram atomics; `LLMX_NO_SELECT1K`), the same ids | selection 589 -> 532 us a token at 32k |
| `attention_vec_merge`: maxima staged once, eight parts loaded ahead (same bits) | merge 214 -> 146 us a token at 32k |
| decode rows on `llmx_kv_index_scores_p` (`LLMX_SCORES16_MIN`, default 1; the same ids) | scores 381 -> 171 us a token at 32k; together -3.2% kernel time at 32k |
| `llmx_delta_step`'s gated norm for all rows at once (same bits) | 4-row step -1 us |
| frequency-ranked draft head (`LLMX_DRAFT_RANK` + `LLMX_DRAFT_VOCAB`; `tools/mi50/draft_corpus.py`, `draft_rank.py`): the draft reads the rows of the ids the model writes most, copied once, argmax mapped back (`llmx_map_ids`) | drafts kept 78/63/39 -> 81/65/51%; served code 144 -> 151, output after 12.7k 129 -> 138 |
| held device copies in a row as one `llmx_copy_list` (`LLMX_NO_COPYLIST`; same bits) | level |
| lv4: Ruby's v4 layout for the routed stacks (`LLMX_LV4`, opt-in; `kernels/mi50_rbmoe.h`, pack at load, `llmx_rbv_*` step, the K tile / stream on lv4 through `WLv4` / `load_lv4`, bit-identical prompt products) | 4-row verify 16.86 -> 16.02 ms, served code 160 -> 174, tg128 +2.3%, pp512 level |
| `LLMX_PROFILE=MI50`: this card reports "AMD Radeon Graphics gfx906", so device_profile.hpp's "MI60 / MI50" row never matched; the env takes it by name | pp512 +7%, decode after 100k 99 -> 106.5 (coop selection), served 137k prompts +8% |
| `LLMX_AUX_F16`: Qwen4's indexer keys (raw + pooled, 640 of 2688 B a token a QSA layer) as f16 | KV capacity 203264 -> 249856 (ubatch 1536), 264192 at 1152 (full 262k); ppl level |
| lv4 packs in place (4096-row staging) | a tight KV budget no longer leaves stacks in file rows beside lv4 ones (wrong logits) |
| `LLMX_FIT_REPORT=1`: the fit's memory parts on stderr | diagnosis |
| `LLMX_KV8`: f16 K/V stored as 8-bit rows (256 int8 + 8 f16 scales, 272 B a 256-value row), readers unpack to halves | capacity 264k -> 340k (one seq), 416k with `--max-seqs 2`; ppl +0.26%, decode level |

Served (draft 3), official / 12-07 morning (ubatch 512) / 12-07 overnight (ubatch 1536, production since): prose 102.3 / 108.2 /
118.5, code 123.4 / 134.0 / 144.5, prompts 12.7k 1061 / 1053 / 1383, 50k 928 / 925 / 1299, 107k 807 / 802 / 1233, 171k 705 / 700 /
1169 tok/s (first token 242 / 244 / 146 s); decode like for like ~+2% (the morning run sat in the slow HBM mode).

## Tried and rejected (don't redo without a new idea)

- **Ruby's MoE split on the file's rows** (`LLMX_RBMOE`, a lane a row at a 1152-2176-byte stride): gate/up 56-80 us vs 29 (the
  lane's reads need Ruby's lane-major layout, which lv4 is); a 64-row tile for every routed group of an lv4 prompt (pp512 -39%).
- **MoE gate/up rewrites** (LDS-staged lane_row, 16-lane teams, the `mi50_k45.h` group form): 24.8 us in the harness but no
  in-model gain against llmx's 28.5; a load-only kernel needs ~20 us. **MoE down** on the head's lane layout: same 30 us (the
  step is one resident block-round, a chain); with weight loads hoisted before the staging: 36 us (loads return in order).
- **Q8_0 head**: slower (108.6 vs 115.7) at the same perplexity. **GSQ-RCO IQ3_XXS model**: +2% ppl, not faster, crashes llmx.
- **Looped-Qwen4**, **Strata** (82.5 / 99.6 on gfx906): dropped.
- **Q8_0 4096-wide rows** split over 2-4 waves: bit-exact, no faster (already 690 of a 730 GB/s ceiling).
- **Sparse attention**: grouped loads 4 slots ahead (256 registers, slower), the `_g4` build for one row (worse), merge prefetch (no change).
- **hcx**: non-temporal weight loads (no change). Measured with stamps: without any weight loads it still takes ~14 us; it is a
  chain (loads, twin, dots, grid barrier, partials, low, up, mix), not bandwidth. A faster hcx needs a structural redesign.
- **llmx_copy for device copies** instead of HIP's: drafted prose -5%.
- **GDN rerun batched over layers**: no faster (256-register waves); **per-row checkpoints instead of a rerun**: extra state
  writes cost about what the rerun costs. **Feeding the next pass on the device**: impossible (engram lookup on the host).
- ROCm 10.1's compiler: decode -6% (build with ROCm 7.2.1, `Dockerfile.build`).
- **Fused MoE step** (up and down in one launch behind a counter, `LLMX_FUSED_STEP`): ~1% slower than two launches; with the
  down weights loaded before the wait (`LLMX_FUSED_PRE`) worse. **Chunked GDN** for prompts (`LLMX_GDN_CHUNK`): correct, pp512
  -8% (the scan's 16-lane broadcast loads). **Prompt GDN at 16 lanes a column** (`LLMX_GDR_L16`): slower (983 vs 818 us).
- **Q8_0 prompt tile** at 128 x 128 (8 x 8 a thread) or double-buffered 128 x 64: bit-identical, 6-12% slower than the tall
  tile (~19 TOPS, 35% of int8 peak). **Union-tile sparse attention**: 8 consecutive rows' selections union to 2.3-2.8x one row's.
- **G8 sparse attention**: prefetch 3 slots ahead, one readlane a head: no change (it is neither the gather depth nor the reduction).

- **2026-12-09** (tools/mi50/README.md, Overnight 2026-12-08/09): gate_up sharing an expert's weights across a verify window's
  entries (slower: registers and LDS), hcx_entry4 with every row's loads first or without the branch on N (none / slower at 1-2 rows),
  upstream's hc_mix_q8 / q8c (`LLMX_NO_ENTRY`, -5% plain), the full or 131072-row draft head (level), grouped sparse attention
  for decode rows (`LLMX_SPARSE_DECODE`, slower), the selection's scores held in registers (slower). Ruby (ruby-gfx906): faster
  code drafting (+20%) and long-context decode, but one conversation's cache and nothing on disk.

- **2026-12-09 evening**: candidate selection from a subset-maxima bound (`LLMX_CAND`, same ids, 73 vs 33 us: barrier-bound), coupled
  drafts (`LLMX_DRAFT_COUPLE`, DICE: lossless, acceptance level at temp 0.8 / top-k 40 / top-p 0.95), rbv_up at 64 VGPRs (two blocks a
  CU: no change, the block's own chain dominates). Upstream's gains (Q8_0, two cards) did not show on one card.

## Ideas left (biggest first, all large)

1. Fuse a layer's many kernels (~441 launches a token, each with a ramp and a chain) into fewer persistent kernels.
2. A structurally different hc entry (it is 16% of a plain token, 21% of a verify).
3. MoE as a different decomposition (expert-major across the step, overlapping the shared expert).
4. Prefill: the Q8_0 tall tile (22-31% of a prompt) and the per-row sparse attention (25% of a long prompt, random 512-byte K/V
   gathers at ~200 GB/s) lead; then the routed K-quant tiles (~12%), the indexer scores (8% at 128k, growing with context), GDN (6%).

## Conventions

- Mark fork code `mi50-qwen4` in a comment; harnesses and records live in `tools/mi50`; update its README with every result,
  including failures. Kernel enum: entries before `kRows16x1` load from the f32 module, later ones from the int16/dot module;
  add names to `kKernelNames` in the same order; optional kernels go in the not-found list.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Keep the VM's `src/` in sync with `sync.sh`
  before building; never let rsync delete comparison binaries (keep them under `src/build*` or `src/prev*`).
- Production: free disk must exceed `LLMX_DISK_CACHE` (24g) + 16 GB or llmx restart-loops; delete test models first. Confirm
  with the user before restarting production unless they said otherwise; after a rebuild, run `full.sh`, update the home-lab
  README and redeploy with `build-image.sh` + `docker compose up -d`.
- Background jobs on the VM: `nohup` with a cleanup trap; anchor `pkill -f` patterns (a loose one killed the ssh session).
