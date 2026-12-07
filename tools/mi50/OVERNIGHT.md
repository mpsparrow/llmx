# Overnight plan: decode kernel fusion and prefill (prepared 2026-12-07, no GPU used)

Production (`docker/llmx` in home-lab) holds 33.6 of 34.3 GB VRAM: nothing can be tested while it runs. In the window:
`cd ~/home-lab-config/docker/llmx && docker compose stop`, test, and at the end `docker compose up -d` with the image that
passed (rebuild with `build-image.sh` only if a change passed every gate; otherwise the current image). Gates as in
`CLAUDE.md`, plus the prompt-path gate below for prefill changes.

## 0. Baselines first (~30 min)

- Decode: `prof.sh build72 64` (have), `attn.sh build72`, `gen.sh build72`, served numbers from `full.sh` (have, 2026-12-07).
- Prefill: profiles at three lengths, since the mix changes with length (attention is per row ~2048 positions past 2k):
  `P=512 KV=8192`, `P=4096 KV=8192`, `P=32768 KV=40960` with `prof.sh` (bench `--p P --n 16 --r 1`); split the trace at the first
  1-column head (`kstat`-style per-kernel totals of the prompt pass, minus the startup `fillBuffer`s).
- Prompt-path quality gate (new, `ppl_prompt.sh`): `perplexity` without `--per-token` (batched prompt passes) on
  `/home/user/bench/ppl.txt` with `--ctx-size 4096` (rows past 2048 take the sparse selection) for the reference build and each
  change; within ~0.02 of the reference. Decode `ppl.sh` and `spec.sh` must stay unchanged for prefill-only changes.

## 1. Decode: the MoE step as one persistent launch (est. 4-10% of decode)

Today (`backend_core.hpp moe_step`, ~line 4192): three launches a layer.
1. `llmx_rtx_route` (f32.gpu): 129 blocks, ~14 us: router + row gate dots (F32 2048 x 256), the twin of h (hq/hd), last block
   picks top-8 (`mf_route`) into `ids`/`weights`.
2. gate/up (`LLMX_STEP_UP_CN`, int16.gpu `gate_up` / `shared_gate_up`): grid `(entries + rows) x ff/32` = 9 x 16 = 144 blocks
   at one row; blocks `x < rows` are the shared expert's (need only hq/hd, not ids); each 32-output slice's epilogue writes
   act = silu(gate) * up and its int8 twin (aq/ad; the shared act's twin into sq/sd).
3. down (`LLMX_STEP_DOWN_CN`, `down`): grid `rows x nin/8` = 256 blocks of 8 output rows over k + 1 experts; stages the k
   entries' act twin in LDS, 16-lane teams run ~4.5 tasks each with `lane_row` (load, then dot, serially), then the combine.
   ~20 us (Q5_K) / ~30 us (Q6_K): one resident round, so it is one block's chain of loads.

Fused kernel (new `llmx_moe_step_q{5,6}_k_fused`, grid = up blocks first, then down blocks; dispatch is in block order, so up
blocks are never starved by waiting down blocks; the up part is the existing code unchanged):
- Up blocks: as today, then `__threadfence(); atomicAdd(up_done, 1)` after the slice epilogue.
- Down blocks: read `ids` (the route launch's output), issue every task's weight loads into registers first (Q6_K:
  `Q6Run` / `q6_run` from kernels/mi50_q6head.h and `q6_team_dot` from tools/mi50/q6team.h, tested on 2026-12-07 inside
  down(), every row matching lane_row's to the last digit; Q5_K: a lane = (block, 32-value sub-block): 16 B of qs, its
  bit of the 32 qh bytes, 6-bit scale/min from the 12 scale bytes, d/dmin), then spin until `up_done == up blocks` (scalar
  load loop with `s_sleep`), acquire, stage the act twins, compute from registers, combine as today.
- Reset: the last down block to finish zeroes `up_done` and its own arrival counter (rtx_route's pattern); a 64-bit
  monotonic target (hcx's `grid_sync64`) is the alternative if a reset race shows.
- Bits: the down dot changes order (a new lane layout), which moved decode ppl 5.609 -> 5.628 on 2026-12-07 (routing noise);
  every decode row count runs the same code, so drafting identity holds. Measure with `gen.sh` and `prof.sh` (the three
  kernels' sum against the fused one) before anything else.
- Step 2: fold the route in (route blocks first, then up; shared-expert up blocks run without waiting; routed up blocks wait
  for an `ids ready` flag the last route block sets; up blocks compute the h twin themselves or wait for it).
- Why it should work where the hoisted down failed: there the staging loads queued behind the weights (in-order returns);
  here the down blocks wait for the up blocks anyway, so the weights arrive during the wait.
- Risks: registers (Q6Run x 6 tasks = 54 VGPRs + twin), LDS for up + down in one kernel (use the larger of the two),
  residency (144 + 256 blocks; down blocks occupy slots while spinning; check with stamps that up blocks are not delayed).

## 2. Decode: the attention layer's small kernels (est. 2-3%)

Per attention layer (10 a token), after the qkv product: `matmul_bf16` x2 (8.8 + 4.2 us: indexer q/k?), `norm_rope` x3,
`copyBuffer`, `kv_write`, `kv_index_all` (or the select kernels past 2k), `sparse_attention_vec256` + `vec_merge256` (9.9 us
for 16 blocks), `sigmoid_mul`. ~60-80 us of mostly launch-bound kernels. Fuse norm_rope x3 + kv_write (+ the copy) into one
kernel; fold `sigmoid_mul` (the output gate) into the attention merge's store. Read `qwen4exp.hpp attention_cache` /
`sparse_attention(block)` (line ~664) and backend `norm_rope` / `kv_write` before writing.

## 3. Prefill (512-token prompt: ~340 ms of kernels, never tuned for gfx906)

| | ms (512) | idea |
|---|---:|---|
| `q8_0_tile8_tall` + `tile8` (dense Q8_0) | 111 | ~17 of ~55 int8 TOPS (dot4); tune tiles later (largest, hardest) |
| routed MoE tiles / streams / mid (Q4/5/6_K) | ~80 | later |
| `sparse_attention_vec256_g4` | 32 | rows <= 2048 positions are dense causal (`kv_index_all`): a tiled flash kernel (Q tile x K/V tile in LDS, online softmax); past 2048 each row its own 2048 ids, tile over rows sharing a KV group's ids where they coincide |
| `gated_delta_rule` (kTb 16) | 27 | chunked form (chunk 64: intra-chunk with the UT/WY transform, inter-chunk state updates), as flash-linear-attention's `chunk_gated_delta_rule`; prompt bits change (the current build gives prompts decode's bits; nothing depends on it but reproducibility) |
| `matmul_rows_f32` (router, row gate: exact rows) | 17 | a multi-row exact kernel (each router weight read once for many rows, each row's sum in exact_row's order) |
| `matmul_rows_bf16` | 14.5 | no BF16 tile on HIP (upstream's are CUDA tensor cores): a plain BF16->F32 FMA tile |
| norms, mixes, `fillBuffer` | ~50 | check whether the prompt pass's fills are per prompt or startup |

Long prompts: the indexer budget is 2048 (`indexer.top_k`); a 50k prompt reads at 933 tok/s (53.6 s). Its attention is ~2048
positions a row for every row: at the vec kernel's ~1.3 TFLOP/s that is the biggest prefill cost at length; profile it first
(`P=32768`). Order: attention (largest at length), router rows and BF16 rows (simple), then chunked GDN, then the tiles.

## Notes for the window

- Build: `sync.sh` then `build.sh build72` (~5 min full, ~2 min for one module). Keep the 2026-12-07 binary as `src/buildp7`
  (`cp -r src/build72 src/buildp7` before changing anything) for A/B.
- Harnesses compile with the engine's flags (`-DLLMX_DOT16` for int16.gpu code); time engine kernels from the built modules.
- Every result, pass or fail, goes into `tools/mi50/README.md`; `CLAUDE.md` gets the new numbers at the end.
