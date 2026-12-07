# Overnight plan: decode kernel fusion and prefill (prepared 2026-12-07, no GPU used)

Production (`docker/llmx` in home-lab) holds 33.6 of 34.3 GB VRAM: nothing can be tested while it runs. In the window:
`cd ~/home-lab-config/docker/llmx && docker compose stop`, test, and at the end `docker compose up -d` with the image that
passed (rebuild with `build-image.sh` only if a change passed every gate; otherwise the current image). Gates as in
`CLAUDE.md`, plus the prompt-path gate for prefill changes. Keep the 2026-12-07 binary as the A/B base:
`cp -r ~/llmx/src/build72 ~/llmx/src/buildp7` before building anything.

## Model facts this plan leans on (read from the GGUF)

41 blocks (40 + the MTP block), `full_attention_interval` 4: layers 3, 7, ... are QSA attention (10), the rest GDN (30).
Attention: 16 q heads, 2 KV heads (8 q heads a KV head), head dim 256, rope dim 64. QSA indexer: 4 heads x 128, keys pooled
4 tokens a group (`compress_ratios` 4), `top_k` 2048: a row that sees at most `whole()` = 2051 positions attends to all of them
(dense causal, `kv_index_all`), past that each row its own 2048 selected positions. GDN: 16 k heads, 32 v heads, 128 x 128 state,
conv 4. MoE: 256 experts, 8 used, ff 512, shared ff 512. PLE / engram: n-gram 3, 8 heads a gram, 16 hash heads of ~10M rows.
Tensor types (UD-Q4_K_XL, per layer one of the two): routed gate / up Q4_K or Q5_K, down Q5_K or Q6_K; **shared expert Q8_0
or Q5_K** (the fused step runs `shared_gate_up` on Q8_0 rows, or the typed lane_row path when it matches the routed type), router
F32, row gate F32; attention q (2048 -> 8192 with the output gate), k, v (-> 512), output: Q8_0 or Q5_K; indexer q (-> 512) and
k (-> 128) BF16; GDN `attn_qkv_gate` (-> 12288), `ssm_out`, `ssm_beta_alpha` Q8_0; hc down / up Q8_0; head Q6_K.

## 0. Upstream first: `gate/stack175` (fetched 2026-12-07, not yet on upstream main)

Upstream's pre-landing stack holds two of this plan's prefill items, measured on Qwen4 over two MI50s:
- `07b82b69` sparse_attention takes a dense limit: a prompt view's rows that see at most `whole()` run attention's causal tile
  (the gfx906 assembly `llmx_attention_tile256_gfx906` path of `attend`) instead of the sparse kernels; qwen4exp skips the indexer's
  q product when every row is under the limit. **2048-token prompts +11%.**
- `5fd7d4d0` F32 / BF16 2048-wide exact rows (router, row gate, the BF16 indexer projections) take a staged multi-row build with
  exact_rows' bits (`llmx_matmul_rows_staged_f32/_bf16`). +1.5% on 2048-token prompts.
- `e402f2c1` a gfx906 kernel set on by default (`--kernels default|generic`): a hand-written Q4_K prompt tile
  (`src/backends/rocm/sets/gfx906/q4_k_tile8_gfx906.s`, 5649 lines) and an int8 repack of Q4_K matrices a role marks. It is
  for dense Q4_K; ours are Q8_0 dense with Q4_K only in routed experts, so expect little here; verify, do not assume.
- `84a262c6` Q8_0 MoE down `_p16` (not our types), `684359c7` route picks by wave_umax (~1%), `1f052252` / `0fa8b6a0` the
  Q8_0 hc mix / join path with code prefetch (we run hcx instead; compare hcx against their mix at our shape once merged).

Plan: `git fetch upstream`; if `upstream/main` has the stack, run `tools/mi50/sync-upstream.sh`, else merge
`upstream/gate/stack175` onto a branch `mi50-qwen4-next`. A trial merge on 2026-12-07 conflicts in 7 hunks of backend_core.hpp
and 1 of int16.gpu: the kernel enum and name lists and the not-found list (take both sides' additions, keep enum and name order
equal), our Q6_K head hook at the top of `rows_launch` (keep it before their staged-rows code), the hcx block at the end of
int16.gpu (keep both), and `sparse_attention`, which upstream restructured around `attention_tiles` and the dense limit: re-apply
our decode split rule there (`sparse_split_ids(slots, rows)`: 64 ids a split for calls of at most 16 rows). Then build, run all
gates (decode ppl, `ppl_prompt.sh`, spec DM 3 and 5, `gen.sh`) and `full.sh`. Expected: short-prompt prefill +10%.

## 1. Baselines (~30 min, before any change)

- Decode short: `tg.sh`, `gen.sh`, `attn.sh` (have numbers for build72 on 2026-12-07; re-take, the card may differ by the hour).
- Decode at long context: `bench --p 32768 --n 64` with a profile (`P=32768 KV=40960 prof.sh build72 64`): the 107k served
  output is 107 tok/s against 119 short, ~0.9 ms a token more; expect the QSA indexer (scores over L/4 pooled keys x 4 heads x
  128, ~6 MB read a layer at 100k) and attention's 2048 positions. Split the decode passes' kernels by name (`kstat.py` on the
  passes after the prompt).
- Prefill: profiles at `P=512`, `4096`, `32768` (prompt pass = trace up to the first 1-column head, minus startup fills).
- Prompt-path quality: `ppl_prompt.sh buildp7 4096 2` (batched passes, rows past 2048 take the sparse selection).

## 2. Decode: the MoE step as one persistent launch (est. 4-10% of decode)

Today (`backend_core.hpp moe_step`, ~line 4192): three launches a layer, 14 + 29 + 20..30 us.
1. `llmx_rtx_route` (f32.gpu): 129 blocks: router + row gate dots (F32 2048 x 256), the twin of h (hq/hd), last block picks
   top-8 (`mf_route`) into `ids` / `weights`.
2. gate/up (`LLMX_STEP_UP_CN` -> `gate_up` / `shared_gate_up`, int16.gpu ~5600): grid `(entries + rows) x ff/32` = 9 x 16 = 144
   blocks at one row. A block = (entry y, slice of 32 gate + 32 up rows): stages the h twin in LDS (`lq`, `ld`; 2048 int8 + 64
   scales), then 16-lane teams take 4 rows each in turn with `lane_row` (a row's units double-buffered: the next unit's load in
   flight during a unit's dots; rows serial), then threads < 32 make act = silu(g) * u (shared: x sigmoid(row gate)) and its
   int8 twin (`twin_value`). The shared expert takes `shared_gate_up` (`half_block_rows`) where it is Q8_0 and the routed
   lane_row path (`typed`) where it is Q5_K; both must keep working in the fused kernel.
3. down (`LLMX_STEP_DOWN_CN` -> `down`): grid `rows x nin/8` = 256 blocks of 8 output rows over k + 1 experts: stages k
   entries' act twin (8 x 512 B), 16-lane teams take ~4.5 (entry, row) tasks each with `lane_row` serially, then the combine
   (`swt[j] * part`, in entry order) + shared down + y0. ~20 us (Q5_K) / ~30 us (Q6_K), one resident round: one block's chain.

Fused kernel (new `llmx_moe_step_q{5,6}_k_fused`, grid = up blocks first, then down blocks; dispatch is in block order, so up
blocks are never starved by waiting down blocks; the up part is the existing code unchanged):
- Up blocks: as today, then `__threadfence(); atomicAdd(up_done, 1)` after the slice epilogue.
- Down blocks: read `ids` (the route launch's output), issue every task's weight loads into registers first (Q6_K:
  `Q6Run` / `q6_run` from kernels/mi50_q6head.h and `q6_team_dot` from tools/mi50/q6team.h, tested on 2026-12-07 inside
  down(), every row matching lane_row's to the last digit; Q5_K: a lane = (block, 32-value sub-block): 16 B of qs, its bit of
  the 32 qh bytes, 6-bit scale / min from the 12 scale bytes, d / dmin), then spin until `up_done == up blocks` (scalar load
  loop with `s_sleep 1`), acquire, stage the act twins, compute from registers, combine as today.
- Reset: the last down block to finish zeroes `up_done` and its own arrival counter (rtx_route's pattern); a 64-bit
  monotonic target (hcx's `grid_sync64`) is the alternative if a reset race shows. Counters in `step_counter()`'s memory.
- Bits: the down dot changes order (a new lane layout), which moved decode ppl 5.609 -> 5.628 on 2026-12-07 (routing noise);
  every decode row count runs the same code, so drafting identity holds.
- Measure first with the three kernels' rocprof sum against the fused one (`prof.sh`), then `gen.sh`, then the gates.
- Step 2: fold the route in (route blocks first, then up; shared-expert up blocks need only h's twin, which they can make
  themselves from h with `twin_value`'s bits; routed up blocks wait for an `ids ready` flag the last route block sets).
- Why it should work where the hoisted down failed: there the staging loads queued behind the weights (in-order returns);
  here the down blocks wait for the up blocks anyway, so the weights arrive during the wait.
- Risks: registers (Q6Run x 6 tasks = 54 VGPRs + twin), LDS of up + down in one kernel (the larger of the two), residency
  (144 + 256 blocks; check with stamps that spinning down blocks do not delay up blocks), Q5_K's lane code is new.
- Not worth redoing: gate/up itself (three rewrites, 24.8 against 28.5 us at best).

## 3. Decode: the attention layer's small kernels (est. 1.5-2.5%)

The chain of one QSA layer (qwen4exp.hpp `sparse_attention`, ~line 1080; times from the 2026-12-07 decode trace):
1. `matmul_group` q (2 x 16 x 256 with the output gate), k, v: one Q8_0 launch (`q8_0_half8_1h2`, 27 us).
2. `matmul_group` index_q, index_k: BF16 (`matmul_bf16` 8.8 + 4.2 us; one group, two launches).
3. `norm_rope_partial` q, k, index_q: three `norm_rope` (4.8, 3.5, 3.0 us).
4. `kv_write` k, v, index_k (4.6 us, a `copyBuffer` 2.7 us before it).
5. `select_kv`: `kv_index_all` (3.7 us) while rows see at most 2051 positions, else pool / scores / select kernels.
6. `sparse_attention`: `vec256` (23 us, 64-id splits) + `vec_merge256` (9.9 us, 16 blocks).
7. `sigmoid_mul` output gate (7.4 us). 8. output product `q8_0_half8_1h4` (15.7 us).
Fusions: (a) the three norm_rope + kv_write as one launch (a block per head, q heads, k heads, index heads, then the cache
writes of k, v and index_k): ~15 -> ~5 us; (b) the output gate into the merge's store (the merge already writes each head's
256 values once): -7 us; (c) the two BF16 products as one launch. ~25 us a layer x 10 = ~0.25 ms a token. Read backend
`norm_rope_partial`, `kv_write`, `sigmoid_mul` and the merge kernel first; the merge also serves dense attention (keep a flag).

## 4. Prefill (512-token prompt: ~340 ms of kernels; profile shares on 2026-12-07)

| | ms (512) | status |
|---|---:|---|
| `q8_0_tile8_tall` + `tile8` (dense Q8_0) | 111 | upstream measured (Vulkan, MI50) a repacked Q8_0 layout at -7.8% tile time but shelved it (decode reads the same layout); ROCm HIP int8 tile efficiency unmeasured here: ~17 of ~55 int8 TOPS |
| routed MoE tiles / streams / mid (Q4/5/6_K) | ~80 | later |
| `sparse_attention_vec256_g4` | 32 | upstream's dense route (section 0) |
| `gated_delta_rule` (kTb 16) | 27 | chunked form (section 5) |
| `matmul_rows_f32` / `_bf16` | 31 | upstream's staged rows (section 0) |

**Long prompts (the biggest lever, ours alone).** Past 2051 positions every prompt row attends to its own 2048 selected
positions with the per-row G4 kernel: per row and KV head ~2048 x 512 B of K and of V read from L2 / DRAM, i.e. hundreds of GB of
cache traffic a layer at 50k rows; the FLOPs (16 heads x 2048 x 256 x 4 a row: ~1.7 TFLOP a layer at 50k) are not the limit.
A 50k prompt takes 53.6 s (933 tok/s). Steps:
1. Profile `P=32768` (section 1) for attention's share and the indexer's (pool / scores / select ~ 128 L multiply-adds a row).
2. Measure how far consecutive rows' selections coincide: a debug env in `sparse_attention` that copies `ids` of a call to the
   host and prints, for tiles of 8 / 16 / 32 consecutive rows of one KV head, |union of selected groups| / 512. If the union stays
   near 1x (likely: neighbouring rows' indexer queries differ by one token), a union tile works.
3. The union tile: a block = (tile of T rows, KV head): the union of its rows' selected groups (4-token groups) staged K/V in
   LDS a chunk at a time, every one of the KV head's 8 q heads of every row against each chunk with a per-row mask (score -inf
   where the row did not select the group or is past it), online softmax per (row, head), each K/V byte read once per tile.
   Bits differ from the vec path (prompt only); `ppl_prompt.sh` at ctx 8192 and 32768 holds quality.

## 5. Prefill: the chunked gated delta rule (est. ~3-5% of prefill)

llmx's rule per token (f32.gpu `gated_delta_rule`): q, k L2-normed (q x 1/sqrt(128)); S <- decay S; m = S^T k; d = beta (v - m);
S <- S + k d^T; o = S^T q; state S is [k 128][v 128] a v head, k heads shared 2 v heads each. Today: 128 blocks (32 v heads x 4
column blocks) walk the prompt's tokens in order: 0.9 ms a layer at 512 tokens (~2.4 TFLOP/s).
Chunked form (chunk C = 64, as flash-linear-attention's naive `chunk_gated_delta_rule`), with g_t = log decay_t and G_t the
in-chunk cumulative sum:
- intra-chunk, parallel over chunks: A = -(diag(beta) K K^T) o exp(G_i - G_j), strictly lower; T = (I - A)^-1 by forward
  substitution (row i += sum_j A[i][j] T[j], j < i); U = T diag(beta) V; W = T (diag(beta) K o exp(G)).
- inter-chunk, sequential per head: V' = U - W S; O = (Q o exp(G)) S + (tril(Q K^T o exp(G_i - G_j)), diagonal kept) V';
  S <- exp(G_C) S + (K o exp(G_C - G))^T V'.
Per chunk and head ~5.8 M multiply-adds against ~4.2 M sequential, but as 64 x 128 x 128 products. Prompt bits change (today a
prompt gives decode's bits); hold quality with `ppl_prompt.sh` and greedy text after long prompts. The state after the prompt
feeds decode: compare the decode-path ppl of text that follows a long prompt between arms.

## 6. Notes for the window

- Order: 0 (upstream stack, the cheapest +10% prefill), 1 (baselines incl. 32k), 2 (MoE fusion), 4.2 (selection overlap, 10
  min) then 4.3 if the union is small, 3, 5. Stop production first; restart it with the best passing image at the end.
- Build: `sync.sh` then `build.sh build72` (~5 min full, ~2 min one module). Harnesses compile with the engine's flags
  (`-DLLMX_DOT16` for int16.gpu code); time engine kernels from the built modules.
- A kernel that spins on another block's counter must have every block it waits for dispatched first (block order) or resident.
- Every result, pass or fail, goes into `tools/mi50/README.md`; `CLAUDE.md` gets the new numbers at the end.
