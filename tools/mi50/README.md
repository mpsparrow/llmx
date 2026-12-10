# tools/mi50: kernel work for Qwen4-35B-A3B on one MI50 (gfx906)

Branch `mi50-qwen4` of the llmx fork. Harnesses that compile one kernel file and time it outside the engine (seconds per
iteration instead of a 5-minute build), and the record of what was measured. Every engine change is gated on: decode-path
perplexity (`perplexity --per-token`, 4 x 1024 tokens, within rounding of the official build's 5.598), greedy text identical with
MTP drafting on and off, and tool calls through Open WebUI.

## The fork and upstream

`origin` (the fork's Forgejo remote, a fork of the mirror a Forgejo mirror of upstream) holds two branches: `main`, upstream llmx's main as it is, and `mi50-qwen4`,
ours on top of it (merges of upstream main, never a rewrite). Forgejo's compare `main...mi50-qwen4` shows everything this fork
changes; each change of substance is marked `mi50-qwen4` in a comment where it sits (one-line wiring, such as kernel lists and constants, is not). `sync-upstream.sh` moves `main` to upstream's
and merges it into `mi50-qwen4`; build and run the gates before pushing the merge.

## Harnesses

| File | What it does |
|---|---|
| `hcbench.cpp` + `hcx.gpu` | the hyper-connection entry (inject + mix) at 4 x 2048 streams, low rank 256, the engine's own code (`src/backends/gpu/kernels/mi50_hcx.h`): `time`, `check` (two kernels' outputs), `rowwise` (an N-row launch against N one-row launches, bit for bit), `stamps` (a `-DHCX_STAMPS` build: each phase's end over the blocks of one cold call); `HC_COLS`, `HC_NOBLK`, `HC_WARM`, `HC_THREADS` |
| `calib.gpu` | calibration kernels: launch cost, a coalesced read of 2.2 MB, with and without a grid barrier, with stamps (`cal_up4s`), and straight-line against looped code (`cal_code_big` / `cal_code_loop`) |
| `moebench.cpp` + `moek.gpu` + `mi50_k45.h` | an MoE step's routed gate/up rows (8 experts x 1024 x 2048, Q4_K / Q5_K) against a CPU dequantization; `MOE_SPREAD=1` reads 8 random experts of 256 |
| `headbench.cpp` + `headk.gpu` | Q6_K rows at 2048 wide against the int8 twin (the LM head's 248320 rows): time, a CPU check, and `HB_BITS` (every column of an N-column run against the 1-column kernel, bit for bit) |
| `attn.sh`, `segs.py`, `gaps.py`, `kdiff.py`, `bursts.py` | rocprofv3 trace tools: sparse attention by generated tokens; a drafted run split into plain / draft / verify passes; gaps between kernels; two traces' kernels a pass side by side |
| `q8bench.cpp` + `q8k.gpu` | Q8_0 one-column rows: the engine's compiled kernels straight from a built module (`int16dot.hipfb`) against kernels under test (compile with `-DLLMX_DOT16`, as the engine's dot module), a CPU check, bits against the engine's, and plain-read ceilings |
| `routebench.cpp` | the fused step's route launch (MfRoute) at 256 experts x 2048, F32, top-8: times kernels and compares their picks; `RT_ROWS` |
| `hc_exp.gpu`, `hcx_v1.gpu`, `hcx_v2.gpu` | earlier hc kernel versions, kept for the measurements below |

## Calibration (MI50, back-to-back launches)

| | |
|---|---|
| empty launch, 60-120 blocks | 1.4-1.6 us |
| 2.2 MB coalesced read, loads issued in a loop | 5.6-7.6 us |
| the same, every load issued before the first is used, 180-240 blocks | 4.85 us (~690 GB/s with the launch) |
| grid barrier (120 blocks) | ~1 us |

## What landed

| Change | Result |
|---|---|
| HC entry on 1024-wide K groups | the fused inject + mix runs for Qwen4: decode 100.3 -> 106.3 tok/s |
| `llmx_hcx_entry` / `llmx_hcx_entry4` | coalesced loads through LDS, equal units over a resident grid, one grid barrier, the mix by each chunk's last arrival; 24.6 -> 16 us at 1 row, 44.8 -> 28.4 us at 3 |
| pair unpacked once for every row (`load_pair`) | 3 rows 29.4 -> 28.4 us, 4 rows 36.3 -> 35.1, bits unchanged |
| `llmx_rtx_route` | each router weight read once for up to 16 rows (every verify window, so drafting identity holds at any `--draft-max`): 4 rows 18.7 -> 14.5 us, the same picks |
| `llmx_q6_k_head1/2/4` (`mi50_q6head.h`) | Q6_K 2048-wide 8-bit rows (LM head, draft head): a lane owns 24 bytes of every row as three 8-byte loads (gfx9 runs unaligned loads), its twin values in registers for the whole call, 4 rows a wave a step. Full head 1 column ~1 ms -> 600 us (694 GB/s), 4 columns 1437 -> 712 us in the model; wider calls launch per 4 columns so every column keeps the 1-column bits. Plain decode 114.4 -> 117.6 tok/s |
| hcx's code read into L2 at its start (`GPU_CODE_PREFETCH_TO`) | a cold call's last block ~2 us sooner; in the model 18.5 -> 17.75 us a call, plain decode 117.3 -> 118.3 tok/s, the same bits |
| the MoE step kernels' code read into L2 at their start (8-22 KB each, ~80 calls a token) | each 0.2-1.3 us shorter; plain decode 118.3 -> 119.2 tok/s, the same bits |
| `llmx_gated_delta_rule_short_v4`: the GDN replay after a partly kept draft (conv + delta rule over the kept rows, every GDN layer, ~1 ms a cycle) at 4 V columns a lane | 16-byte state loads and stores where a lane of one column moved 4 bytes; 30.3 -> 22.1 us a call, the same bits; drafted greedy (gen.sh) prose 98.2 -> 99.0, code 111.2 -> 117.1 tok/s. `LLMX_NO_GDR4` keeps the old build |
| a rerun's convs as one launch (`unordered` stretches queue `causal_conv_silu`, `llmx_causal_conv_silu_jobs` runs a job a layer) | ~27 launches of 32 blocks became one; rerun wall time a drafted run 58.5 -> 43.1 ms (~0.6% of drafted decode), the same bits. `LLMX_NO_RERUN_BATCH` |
| draft head on the first `LLMX_DRAFT_VOCAB` rows | a 1-row head 781 -> 276 us at 65536 |

## Tried and left off (with why)

- **MoE gate/up (3 attempts).** lane_row on LDS-staged rows: 62-73 us (bank conflicts, spills). A 16-lane team on 16-byte chunks:
  77-103 us, then 26-28 us once a byte pointer into a register (scratch) and a non-inlined function (a stack) were removed. The
  group form (`mi50_k45.h`: 32 lanes a row, a lane a 32-byte nibble group with its header, no LDS): 24.8 us under rocprofv3 in
  the harness, 27 us in the model routed-only but 33 with the shared expert's 16 heavy blocks, against llmx's 28.5. A load-only
  kernel of the same pattern needs ~20 us, so a perfect kernel saves ~0.3 ms a token. Removed from the engine (the header lives here for moebench).
- **MoE down, Q6_K at ff 512, on the head's lane layout** (a 16-lane team a row, five loads a lane a task instead of lane_row's
  36, every task's loads issued first): the same 30 us a call in the model (rows matched lane_row's to the last digit). The step's
  256 blocks are one resident round, so a call is one block's chain (stage the twin, load, reduce, combine), not load issue.
  With the weight loads hoisted before the twin's staging (ids read from global): 36 us, worse; a wave's loads return in issue
  order, so the staging waited for the weights anyway, and the held rows cost occupancy.
- **Sparse attention: each stream's slots loaded 4 at a time** (same order and bits): 56 -> 88 us at the ceiling (registers, occupancy).
  **The grouped build (`_g4`, 4 heads share K/V) for one row**: 60-88 us. **The merge's max by a wave and its loads 8 splits ahead**: 10.6 us either way.
- **Device copies on llmx_copy instead of HIP's** (a drafted verify saves ~112 inputs a pass at ~3.4 us each): drafted prose
  99.1 -> 94.5 tok/s, code unchanged; HIP's copies kept.
- **The 4096 -> 2048 Q8_0 output rows** (`q8_0_half8_1h4`, 2048 rows, 40 calls a token; ~560 GB/s in the model): in q8bench the
  engine's kernel runs 12.9 us (690 GB/s) against a plain read's ceiling of 12.2 us (two waves a row; one wave a 4352-byte row
  reads at only ~200 GB/s, the rows' starts meeting the same channels). The same lanes and order split over 2 or 4 waves a row,
  each continuing the lane's sum from the wave before through LDS, are bit for bit the held build's but no faster (12.9-13.2 us).
  The 2048-wide rows (`q8_0_half8_1h2`) already run at the read's 830 GB/s. Nothing to take here.
- **The rerun's delta rules as one launch** (27 layers' jobs): 616 us against 27 x 22 us one by one. Each wave holds its 64 state
  values (the v4 build takes 256 registers, one wave a SIMD); bounded to 128 registers it spills to scratch (844 bytes a lane) and
  takes 1366 us. A layer's state is 2 MB read + 2 MB written; its pure copy in this layout takes 12.7 us a layer (`cal_state_copy`).
- **Per-row state checkpoints in the verify pass instead of a rerun** (not built): writing 3 more states a verify (~180 MB in this
  layout at ~300 GB/s) costs about what the delta-rule rerun costs (~0.6 ms a cycle); only the saved inputs' copies (~0.38 ms) would go.
- **The next decode pass recorded before the host has the token** (llmx's fed decode, `Scheduler::form_fed` / `Model::step_ahead`):
  not possible for this model. `Model::feeds()` refuses a model with lookup layers: each pass's engram rows are found by hashing
  the token ids on the host and read from the 20.7 GB table in host memory (`--lookup-storage file`), which cannot sit beside the
  23.6 GB of weights in 32 GB. The ~180 us a token between a pass's argmax and the next pass's first kernel is that round trip.
- **GSQ-RCO IQ3_XXS model.** +2% perplexity, 62 vs 65 tok/s in llama.cpp, and llmx faults on the file (upstream's too).

| decode sparse attention on 64-id splits (calls of at most 16 rows; prompts keep 256) | Qwen4's 16 heads x 9 splits were 144 blocks of per-slot load chains: once ~250 tokens are generated (attention reads them all, the prompt through its selection) 56 + 5 us a layer -> 27 + 11 us; tg400 after a 512 prompt 113.8 -> 115.1 tok/s, tg128 -0.3% |

## Overnight 2026-12-07 (upstream `gate/stack175` merged; build72 / build73 against the 12-07 production binary `buildp7`)

Results as measured, one line a change (switches in `backend_core.hpp`; "opt-in" ones are off by default):

- **Scratch planner** (`qwen4exp`: `dense_attention` only for a dense MTP block): Qwen4's MTP block is QSA (compress ratio 4), so the
  dense rows' partials (rows x 16 heads x 64 splits x 258 floats, ~1 MiB a prompt row) were reserved for nothing. KV capacity at
  production's flags: ubatch 512 224192 -> 262144 tokens (the model's limit), 1024 172608 -> 245760, 1536 -> 229376.
- **Indexer scores of a call's rows in one kernel** (`llmx_kv_index_scores16`, `LLMX_NO_SCORES16`): first build (8 groups a block, q
  staged per block) slower than the per-row kernel at 32k (904 vs 975 tok/s prompt, everything else equal): 128 blocks, one LDS
  read per FMA. Reworked: 4 groups a team, each LDS read feeds 4 FMAs, 32 groups a block (see below for its numbers).
- **Selection 64 rows a call** (`LLMX_SELECT_ROWS`, default 64 from 16): 893 -> 904 tok/s at 32k (+1%).
- **Selection overlap** (`LLMX_SEL_STATS`, 16k prompt): the union of 8 / 16 / 32 consecutive rows' selections is 2.3-2.8x / 2.9-3.6x /
  3.6-4.5x one row's 2049 positions, so a union tile would attend 2.5x the positions: not built.
- **Chunked gated delta rule** (`llmx_gdn_chunk_prep` / `_scan`, 32-token chunks, opt-in `LLMX_GDN_CHUNK`): correct (prompt ppl
  4.4595 vs 4.4856 token rule vs 4.4606 production, one 4096 window) but pp512 1596 -> 1476 tok/s: the scan's per-chunk products
  are 16-lane broadcast loads from global (W, gamma Q, decayed K per column block), which the address units serialize.
- **Q8_0 prompt tile 128 x 128** (`llmx_q8_0_tile8_big`, 8 x 8 a thread, double-buffered, opt-in `LLMX_Q8BIG`): bit for bit the tall
  tile's, but 16.8 vs 18.7 TOPS (512 x 12288 x 2048), 10.2 vs 13.9 (512 x 2048 x 4096): 199 registers, one wave a SIMD.
  (`tilebench.cpp` times a tile from a built module.) The same at 128 x 64, 8 x 4 a thread, two blocks a CU (`_db`, 127
  registers): 17.7 vs 18.9 and 12.4 vs 14.0 TOPS. Both removed; the tall tile runs at ~35% of the int8 peak, apparently its ceiling here.
- **Fused MoE step** (one launch, up blocks then down blocks behind a counter): v1 on, tg128 112.5 -> 120.6 (single runs);
  v2 (`down_pre`, the down blocks' weights loaded before the wait, opt-in `LLMX_FUSED_PRE`) 108.0, slower.
- **Online-softmax rescale skipped below the running maximum** (`attention_vec`, `sparse_vec_grouped`): exp(0) = 1, the same bits.
- Decode perplexity build72 5.6131 vs 5.6052 production; drafting identity (DM 3 and 5) identical.
- **Bimodal decode** (found while A/B-ing): tg128 ~111 or ~121 tok/s per process, stable within one; sampled clocks show the slow
  runs holding HBM at 800 MHz (fclk 1080) where the fast ones run 1000 (fclk 1278); every kernel 4-15% slower. CPU pinning: no
  effect. Single-run decode A/Bs before this were confounded (the fused step's "+7%" was mode luck). `ab.sh` interleaves and
  reports per-mode medians: fused step off 121.5 / on 120.2 (made opt-in), `qsa_prep` +1.1%, gated merge +0.6%.
- **Prompt GDN, 16 columns a block** (`llmx_gated_delta_rule_p16`, contiguous 16-value runs a lane, 16-byte LDS reads, 8 tokens a
  stage): ~900 -> 790 us a layer, pp512 +2.5%. Loads a stage ahead and the next token's q/k read during the token: 818 (no gain);
  16 lanes a column (`LLMX_GDR_L16`): 983 (worse). Not latency, not LDS; left at the 8-lane build.
- **Sparse attention, prompt rows.** `_g4` with ids staged in LDS and the next slot's K/V loaded during the current one: 131
  registers, 982 tok/s at 32k (one wave a SIMD) -> bounded to 2 waves (125 registers) 1139 (+3% over 1105); 3 waves spills (592).
  `llmx_sparse_attention_vec256_g8w` (8 heads a block, a wave a slot, 4 dims a lane, wave-uniform softmax): 1145, with exp2
  1185; heads' reductions side by side + row-broadcast DPP 1315 at 64k (from 1307). Two or three slots in flight by register
  rotation: no gain (a copy of a load's destination waits for it); with fixed buffers and unrolled takes: spills at 128 registers
  (1008 / 865 at 64k). Still ~200 GB/s effective on random 512-byte K/V rows: 25% of a long prompt.
- **Prompt indexer scores, 8 lanes a group** (`llmx_kv_index_scores_p`): 16-term chains and 3 in-row exchanges a head where the
  per-row kernel takes 4 terms and 5 exchanges a lane: 64k prompt 1206 -> 1307 tok/s; prompt ppl 8192 3.9519 vs 3.9456.
- **F32 / BF16 prompt products on the F32 tile** (`llmx_bf16_wide_tile`; gfx906 has no BF16 tile, the exact staged rows run at
  ~1 TFLOP/s): BF16 indexer projections 1690 -> 799 us a 1536-row call; +0.4% at 64k.
- **ubatch** at 64k (build75): 512 1107, 1024 1178, 1536 1206 tok/s; selection at 128 rows a call: +0.6% at 128k but the state
  and scores cost 16.7k tokens of context (229376 -> 212672): left at 64.
- After deploying: g8w with the queries in LDS and two fixed K/V buffers (128 registers, no spill): 1288 vs 1313 tok/s at 64k
  (slower). The tall Q8_0 tile bounded to 3 waves a SIMD: 84 registers and 124 bytes of scratch (not run). Note that
  `LLMX_TILE8_BOUNDS` expands to `__launch_bounds__(kThreads)` under HIP: its blocks argument does nothing there.
- **Final (build76, deployed)**: decode ppl 5.60519 (= production's), drafting identity DM 3 / 5, prompt ppl 4096x2 4.7383 (4.7308),
  8192 3.9547 (3.9442). Served against the morning's production binary (ubatch 512 vs 1536): 171k prompt 700 -> 1169 tok/s,
  107k 802 -> 1233, 50k 925 -> 1299, 12.7k 1053 -> 1383; prose 108.2 -> 118.5, code 134.0 -> 144.5 (the morning binary ran in
  the slow HBM mode: like for like decode ~+2%). Profile at 128k (ubatch 1536, 1239 tok/s): g8w 24.6%, Q8_0 tall tile 22.6%,
  scores_p 8.1%, GDN 6.0%, routed K tiles ~12%, select_wide 4.2%.

## Official MTP update (2026-12-07; `vm/mtp.sh`, `vm/dm.sh`)

Qwen's new MTP weights, in Unsloth's re-released UD-Q4_K_XL shard 1 (only `blk.40.*` differs; same tensors and layout; patched
in place by Unsloth's `MTP/graft_mtp.py`, then `split_hc.py`). On build76: decode ppl 5.60519 on both files, drafting identity
DM 3 / 5. Greedy `gen.sh` at DM 3, old -> new: code 107-115 -> 146-155 tok/s (drafts kept 139/67/11 of 166 -> 106/86/62 of 129),
prose about level (72-102 -> 92-104). Forced deeper drafts (`generate` does not price depths) are slower: code DM 4 130-136,
DM 5 124-130. Served (llmxbench, sampled) code 137-145 -> 144-152, 12.7k-prompt output 120-121 -> 125-127, prose level.
Served draft-max 3 / 4 / 5 are level: in every pair of back-to-back servers the second measured ~5% faster (prose 113 vs 119,
pp 1377 vs 1387) whichever depth it ran, in both orders, so a served A/B must alternate the order. Production keeps draft-max 3.

Upstream main land-20261207b/c merged on branch `merge-test-1207` (build78: host-cache pinned rings, 16-byte prompt-tile
stores, upstream's MoE step code prefetch in place of ours): decode ppl 5.60519, prompt ppl 4096x2 4.73829 (= build76),
drafting identity DM 3. No gain here (`vm/quick.sh`): pp512 1668 vs 1662, tg128 fast mode 121.4 vs 122.0, served prose / code
level, 12.7k-prompt output 128-129 vs 138-140 (two runs each, order alternated). LLMX_FUSED_STEP=1 on build78: 120.7, level.
`power_dpm_force_performance_level=high` holds mclk at 1000 MHz but fclk still sits at 1080 (of 1278), and tg128 is still
bimodal (112 / 121) with it: the slow mode is fclk, which `high` does not pin.

## Overnight 2026-12-08/09 (Ruby, upstream land-20261208, long-context decode; branch `merge-test-1208`)

**Power level.** `vm/pmode.sh`, 4 interleaved rounds of pp512 / tg128 a mode on build79: `auto` 4/4 fast (122.0), `high` 4/4
fast, plain `manual` 4/4 slow (112.9), manual with fclk pinned (pp_dpm_fclk 7) 1/4 fast, with mclk pinned (pp_dpm_mclk 2) 2/4.
Entering manual mode puts the card in the slow mode, and fclk / mclk read back at their top levels in both modes, so the
12-07 note (the slow mode is fclk at 1080) was wrong. `high` stays right for production, though it is not immune: 1 of 3
tg128 runs in one later `ab.sh` still came out slow. Decode is power-limited: SCLK 1650-1690 MHz at the 178 W cap, not 1800.

**Ruby** (github.com/G0ldd1/ruby-gfx906, v1.1.8, Docker image; own gfx906 engine on llama.cpp's CPU side; the Q8_0 engram table
via our llmx shard 2 as the split sibling, `vm/ruby/`). Served, same requests (`vm/cmpbench.py`, greedy, 512 tokens, thinking
off; power level high), Ruby MTP 2 / MTP 1 / llmx build79 draft 3 / draft 1: prose 115-120 / 125.5 / 118-119 / 120, code
167-175 / 154 / 139-146 / 131, 12.7k prompt 1290-1310 / 1291 / 1263-1403 / 1404, 59k 1200-1218 / - / 1240-1294, 117k
1172-1191 / - / 1197, output after 117k 135 / - / 109 tok/s. Its verify is cheaper relative to a plain pass (G9_MTP_PROF: verify
body 9.9 / 12.4 / 14.8 ms at 2 / 3 / 4 rows against 8.2 a plain token; llmx ~12.0 / - / 16.7 by profile sums). It keeps one
conversation's state (checkpoints in VRAM and host RAM), nothing on disk and no second conversation's KV: not a production
candidate (the user's must-haves include a prompt cache that survives restarts). Under rocprof Ruby's step-route kernel
(a last-block counter) balloons and the run drops to 81 tok/s: its kernel profile is not usable.

**Upstream land-20261208 merged** (build79): decode ppl 5.60519, prompt ppl 4096x2 4.73824, drafting identity DM 3; level
(pp512 1666 vs 1662, tg128 fast 121.6, served prose / code level, prompts +1%). Conflicts kept both: upstream's prompt score
tile by default and the fork's 64-row kernels under `LLMX_NO_SCORES_TILE` (50k / 107k: 1246-1256 / 1203-1212 tile, 1255-1261 /
1222-1226 fork); `llmx_rtx_route` first, upstream's one-row `llmx_moe_step_route_j4` under `LLMX_NO_RTX` (level).

**Tried and dropped tonight** (each measured; reverted unless noted):
- `LLMX_NO_ENTRY` (upstream's stream-first `llmx_hc_mix_q8` for 1 row, `llmx_hc_mix_q8c` for 2-8): tg128 -5% (115.2 vs 121.4);
  in a 4-row verify q8c is 40.1 us against hcx4's 43.3, but taking it only for verifies would give a row other bits than
  decode. Kept as a switch (default off).
- hcx_entry4 loading every row's phase-2 inputs first: 43.38 vs 43.25 us (none). Rows without the branch on N (rows past N
  redo row 0): same bits, 4 rows 37.3 vs 37.8 us, 2 rows 29.2 vs 24.7, 1 row 26.5 vs 19.0 (hcbench): worse. Stamps (cold, 4
  rows vs 1): twin phase ends 16.2 vs 9.8 us, low 27.4 vs 14.2, last block 36 vs 18: the per-row low/twin chains in every block.
- gate_up taking all entries of one expert in a window (`lane_row_m`, same bits): 105 VGPRs and 12.8 KB LDS (from 69 / 3.4 KB),
  up step 114 vs 75 us at 4 rows, decode slower: L2 already serves the repeats.
- Draft head vocabulary (served, 2 rounds): 65536 kept 70.8 / 69.6%, full 75.5 / 73.5%, 131072 71.5 / 71.8%; tok/s level within
  noise (the full head's cost eats its acceptance). Production keeps 65536.
- delta_step's gated norm for all rows at once (kept, same bits): 37.4 vs 38.3 and 34.6 vs 35.8 us at 4 rows.

**Long-context decode** (`vm/longprof.sh`: rocprofv3 of `bench --depth N --p 1 --n 128`; `vm/tail_kern.py` keeps the kernels after
the history fill; `vm/cmp_prof.py` compares two runs per kernel and divides by the mode factor of untouched kernels, so a process's
HBM mode does not pass for a change; tok/s A/Bs at depth swing 8% with the mode and settled nothing tonight). build79, plain
decode: 122 tok/s short, 107 at 16k, 102 at 100k. Decode kernels a token at 16k / 100k: select_wide 590 / 629 us (5 launches
a layer), sparse attention 484 / 488 + merge 211 / 218, indexer scores 193 / 546. The step from short to 16k is the QSA
machinery switching on, not growth with length. Changes (each with the same ids as build79: greedy ids at 6k and 25k prompts
equal, plain and drafted; decode ppl 5.60519, prompt ppl 8192 3.95453 as build79):
- `llmx_kv_index_select1k` (`LLMX_NO_SELECT1K`): both selection forms' ids for up to 16 rows in one launch, 1024 threads a row:
  three histogram passes (11, 11, 10 bits) with a wave's lanes of one digit added by one atomic (ballot; plain LDS atomics
  serialized on the few top digits: at 100k it was slower than the wide form), one count pass over a thread's run, one scan,
  in-order emission. 589 -> 532 us a token at 32k. Holding the scores in registers (a contiguous run a thread, read once) was
  slower: 32 a thread spilled (800 us), 16 a thread 727 us (the one read is uncoalesced).
- `attention_vec_merge`: the parts' maxima staged once, eight parts' values loaded ahead (same bits): merge 214 -> 146 us a token.
- Decode rows on `llmx_kv_index_scores_p` (`LLMX_SCORES16_MIN`, default now 1; the same ids): 381 -> 171 us a token at 32k.
- Together at 32k: kernels 9173 -> 8881 us a token (-3.2%), wall 9781 -> 9504.
- Grouped sparse attention for decode rows (`LLMX_SPARSE_DECODE=g4 / g8w`, default off): 596 / 520 against 482 us: slower.
- **Candidate build92** (this branch; image `llmx-mi50:candidate` on the VM, production untouched): greedy ids at 6k / 25k equal
  build79's, plain and drafted; drafting identity DM 3 / 5; decode ppl 5.60519; prompt ppl 4096x2 4.73824, 8192 3.95453; tool
  calls (thinking off / high) OK. Served against production's build76 in one session, order 92 / 76 / 76 / 92 (`vm/cmpbench.py`):
  prose 118.4, 114.8 vs 112.9, 118.3; code 141.4, 147.6 vs 143.6, 149.4 (level, mode noise); the server's ms a pass after a 69k
  prompt 19.92, 20.71 vs 20.25, 21.33 (-2.3%), after 137k 19.89, 22.34 vs 21.92, 23.05 (-6%); prompt reading level.
- The slow mode is not fclk under `high` either: sampling pp_dpm_fclk during tg128 shows level 7 (1278) in slow (112.8) and fast
  (121.6) runs alike, and the COMPUTE power profile does not change it (`q11`, 3 rounds).

## Ruby ports (2026-12-09, day; branch `merge-test-1208`)

**Where Ruby's drafted speed came from.** Ruby's G9_MTP_PROF on the red-black-tree prompt (ms a cycle, depth 1 / 2 / 3): verify body
9.82 / 12.03 / 14.24, draft steps 1.37 / 2.48 / 3.57, total 12.05 / 15.45 / 18.85 at 1.89 / 2.66 / 3.22 tokens a cycle. llmx's draft
step is cheaper (~0.5 ms with its head); its verify is not: the server's own price table (fast mode) gives 8.2 / 12.6 / 14.3 / 16.9 ms
for 1 / 2 / 3 / 4 rows against Ruby's ~7.9 / 10.7 / 13.0 / 15.3. Most of the rest of the code-reply gap was acceptance: llmx's head on
the first 65536 ids kept 76 / 62 / 47% of drafts at positions 1 / 2 / 3 where the full vocabulary keeps 89 / 74 / 58% (Ruby 88 / 74 /
60%). Engram lookups wait 0.2-0.35 ms a pass in serving (the server's lookup_wait_ms), not the 1.2 ms a rocprof trace of a cold
generate shows.

**Frequency-ranked draft head** (`LLMX_DRAFT_RANK`, kept): the draft reads the head rows of the LLMX_DRAFT_VOCAB ids the model writes
most, a copy made at the first draft (llmx_map_ids maps the argmax back), room for it kept in the plan (memory_kept). The ranking:
`draft_corpus.py` (220 of the model's own replies at temperature 0.7, code in 20 languages, prose, structured output, tool calls,
30% thinking; 116k tokens, 12318 distinct ids) then `draft_rank.py`. The first 65536 ids cover 96.95% of those tokens and miss
<|im_end|>, <think>, </think> and <tool_call> (all above 248000). Generate, DM 3, 512 tokens: red-black tree 137.5 / 147.2 -> 154.9 /
161.1, LRU cache 130.0 / 146.3 -> 148.5 / 155.7 tok/s (ranked 32768 alike, 16384 a little lower, the full head 145-148). Served
(cmpbench, greedy), production build92 against build95 ranked, alternating, same-mode pairs: code 144.0 -> 150.9 and 145.7 -> 153.8,
output after 12.7k 128.9 -> 138.1, after 59k 122.4 -> 126.6; prose and prompts level. Drafts kept by position: 78 / 63 / 39 -> 81 / 65 /
51%. Same text (drafting is lossless; spec DM 3 / 5 identical).

**Copy lists** (`LLMX_NO_COPYLIST` off switch, kept): device copies held in a row flush as one llmx_copy_list launch (a verify's ~110
saved-row copies). Same bits; price table level (4 rows 16.86 vs 16.98 ms).

**Ruby's MoE split on the file's rows** (`LLMX_RBMOE`, opt-in, dropped): a lane a row and a wave a superblock (k_q4_gu / k_q4_down) on
GGUF's own blocks: gate/up 80 us (nontemporal loads re-read each line from memory) or 56 us (plain loads; the shared expert's
lane-a-row reads at a 2176-byte stride the slow part) against llmx's 29. tools/mi50/rubymoe.cpp (Q4_K gate/up, 8 routed rows):
file rows 27.3 us, Ruby's v4 layout 20.2 us at one row, 77.9 / 55.6 at four. (build95 and build96 ran this by default; their plain
tg128 of 87 / 107 tok/s in later A/Bs is that, not the machine.)

**lv4: Ruby's v4 layout for the expert stacks** (`LLMX_LV4`, opt-in while the prompt path is tuned): the load repacks every routed
gate, up and down stack (Q4_K / Q5_K rows of 2048, Q5_K / Q6_K rows of 512; 120 stacks) in place through the Q4_K repack's machinery
(repack_matrix, layout id 2), the units' 16-byte words lane-major (llmx_pack_lv4). Decode and verify steps on llmx_rbv_up / down
(routed rows from lv4, the shared expert a wave a row); prompt products first on a grouped lane-a-row kernel (llmx_lv4g_*), then on
the K tile's own body reading lv4 through an accessor (WLv4; llmx_lv4t_*). Gates: decode ppl 5.60232, prompt ppl 4096x2 4.73146,
drafting identity DM 3 / 5. Plain kernels a token: gate/up Q4_K 28.9 -> 31.9, Q5_K 32.8 -> 31.3, down Q6_K 29.7 -> 23.2, Q5_K 20.5 ->
23.2 us. Served (ranked head), fast mode: price table 8.22 / 12.56 / 14.31 / 16.86 -> 8.07 / 12.42 / 13.75 / 16.02 ms, code 160.4 ->
174.4 tok/s, output after 12.7k 149.2; with the grouped prompt kernel pp512 1691 -> 1381 and 12.7k prompts 1405 -> 1170 tok/s.
The prompt products then went onto the file rows' own builds reading lv4 (a 64-row tile for every group first: pp512 1036; then the
same split as the file rows, stream / narrow / mid / tile, and the stream's lane loads as quads): pp512 1659 vs 1670 in one A/B,
prompt ppl 4096x2 4.73824 and 8192 3.95453 (the file rows' bits), tg128 fast mode 121.5 -> 124.3. Kernels a pp512 call: Q4_K tile
714 -> 685, Q5_K 538 -> 545, Q6_K 500 -> 623 (its second block of a pair sits 2 bytes off its words: three-word reads), streams
381 / 203 / 288 -> 363 / 177 / 285 us. The pack: 120 stacks, 0.7 s at load.

**Candidate build100** (ranked head 65536 + lv4; image `llmx-mi50:candidate2` on the VM; the ranking at /models/llmx-draft-rank.bin):
served against production's build76 at production's flags, alternating 76 / 100 / 100 / 76, same-mode pairs (fast, then slow):

| greedy | prose | code | after 12.7k | 69k read / out | 137k read / out |
|---|---:|---:|---:|---:|---:|
| build76 fast | 118.3 | 153.2 | 136.8 | 1261 / 125.0 | 1182 / 109.9 |
| build100 fast | 120.1 | 173.7 | 147.4 | 1271 / 129.1 | 1181 / 106.3 |
| build76 slow | 110.3 | 146.6 | 129.7 | 1265 / 115.4 | 1188 / 109.8 |
| build100 slow | 114.2 | 161.7 | 145.0 | 1265 / 121.7 | 1177 / 114.1 |

Price tables (1 / 2 / 3 / 4 rows, fast): build76 8.25 / 12.14 / 14.75 / 18.71, build100 8.03 / 11.57 / 13.80 / 16.12 ms. Sampled as
Open WebUI asks (temperature 0.8, top-k 40, top-p 0.95; `cmpbench_t.py`), fast / slow pairs: prose 115.0 -> 119.2 / 105.4 -> 111.4,
code 147.7 -> 169.8 / 132.6 -> 154.8. KV capacity at production's flags 211,200 -> 203,264 tokens (the ranked head's room).
Ruby for reference (greedy): prose 115-120, code 167-175, output after 117k 135: code now level, long-context output still behind.


## Upstream nightly 2026-12-09, the MI50 profile, f16 indexer keys (2026-12-09 evening; branch `merge-test-1209`)

**Upstream land-20261208b merged** (merge 410872e5; build101): upstream's own fused QSA prep (`norm_rope_kv_aux`) and gated
sparse merge replace the fork's `qsa_prep` / `sparse_attention_gated`; its BF16 wide tile replaces the fork's identical one; the
phased prompt sparse build sits in the G4 branch behind the fork's g8w. Gates: decode ppl 5.60232, drafting identity DM 3; plain
pp512 / tg128 level (1683 / 124.4 fast mode). Upstream's gains were measured on Q8_0 over two MI50s and do not show on one card.

**The MI50 profile never matched this card** (`LLMX_PROFILE=MI50`): the HIP runtime names it "AMD Radeon Graphics gfx906", and
device_profile.hpp's row is "MI60 / MI50", so every build ran the default profile (no cooperative selection, default prompt
rows, tall-tile and stand-in thresholds). With the row taken by name: pp512 1658-1684 -> 1787-1813 (+7%), tg128 level, decode
after 100k 99.0 -> 106.5 tok/s (selection 1160 -> 317 us a token: upstream's `llmx_kv_index_select_coop`), the same ppl
(5.60232, prompt 8192 3.95453) and drafting identity. Served (build103 = merge + profile, against candidate2's build100, same-mode
pairs): short prose / code level, 12.7k prompts 1391 -> 1476, 137k prompts 1183 -> 1279, code after 137k 132-135 -> 142-144 tok/s.

**KV memory** (`LLMX_FIT_REPORT=1` prints the fit's parts): at production's flags weights 22851 MiB, KV + state 6002, drafter KV
570, embedding / head / drafter 1265, prompt activations 1008 (ubatch 1536), scratch 498, kept 277 (graph execs 128, ranked head
117) of 32550 free. A QSA layer keeps 2688 bytes a token: K and V 1024 each (f16) and 640 of indexer keys (raw 128 f32 + pooled 32),
where Ruby keeps pooled f16 keys only. Capacity by ubatch (f32 keys): 1536 203264, 1024 237568, 768 245760, 512 253952; checkpoints
2 -> 1 adds only 2k now, the ranked head costs 4k. `--ctx-size` does not shrink the position tables (256 MiB, the model's 1M).

**f16 indexer keys** (`LLMX_AUX_F16`): raw and pooled keys as f16. Capacity: ubatch 1536 249856, 1280 260096, **1152 264192**
(the model's 262144 fits), 1024 254016, 896 274432 (block-granular). Gates: decode ppl 1024 5.60232 (same), 6144 3.94306 ->
3.94498, 16384 3.42672 -> 3.41571, prompt 8192 3.95453 -> 3.95713, drafting identity, tool calls. Scores kernel at 100k -18%.
Served against build103 (same-mode pairs): level (prose 121.3 / 121.3, code 170.6 / 174.3, after 137k 148.9 / 146.9 fast).
Prompt speed by ubatch at 32k: 1536 1452, 1024 1423, 896 1413 tok/s.

**lv4 load bug found and fixed**: the pack needed the stack's size in free memory again; when the KV budget had taken it (a
per-token perplexity run with f16 keys), 24 down stacks kept the file's rows beside lv4 gate/up and the logits were wrong (ppl
460718). lv4 keeps each 64-row group in its file bytes, so the pack now runs in place through a 4096-row staging copy.

**Tried tonight, not kept on by default**:
- `llmx_kv_index_select_cand` (`LLMX_CAND`; TokenSpeed PR 3850's bound from subset maxima, then radix over the short list):
  the same ids (decode ppl 6144 3.94306 both), but 73 us a 100k row against the cooperative selection's 33: one block a row is
  barrier-bound on gfx906 (~50 block barriers).
- Coupled drafts (`LLMX_DRAFT_COUPLE`, DICE arXiv 2611.27891: the draft drawn with the uniform the verify row will take):
  lossless (temp 0.8 text identical off / argmax / coupled over 3 seeds); kept at positions 1-3: seed 7 75/61/47% argmax vs
  77/62/45% coupled, seed 23 87/74/54 vs 88/72/53: level. At top-k 40 / top-p 0.95 the sampled token is mostly the argmax.
- rbv_up at 64 VGPRs (two 512-thread blocks a CU, so 72 blocks in one round): 32.0 vs 32.1 us, no change; the step is the
  block's own stage -> load -> dot -> store chain, not residency. MonoMoE (arXiv 2609.04244) reaches 21% of H200 bandwidth at B=1;
  ours is ~34% of the MI50's.
- The fork's indexer kernels marked positional (kept): tg128 at 32k 113.0 / 112.9 and 104.4 / 105.0, level.

Decode budget at 100k (build105, a token): hcx_entry 1378 us (77 launches), Q8_0 rows 2010, routed MoE 2285, head 601, route
548, GDN 515, sparse attention 650, selection 325, scores 322; wall - kernels ~950 us.

## 8-bit KV, Q8_0 MTP head, two sequences (2026-12-10; build111)

**`LLMX_KV8`**: an f16 cache side stored as 8-bit rows: each 256-value K or V row is 256 int8 codes then 8 f16 scales, one a
32 (272 bytes against 512). `kv_store` quantizes a row's 32 values across 32 lanes (absmax, the f16-rounded scale), and every
reader turns codes back into halves as it loads (`kv_h8` / `kv_h4` / `kv_get` / `load8`), so each attention kernel runs its f16
path unchanged. The hand-written gfx906 prompt tile and the fused gated builds read f16 only and are skipped under it. Gates:
decode ppl 5.60232 -> 5.61677 (+0.26%), 6144 3.94498 -> 3.9573, prompt 8192 3.95713 -> 3.95044, drafting identity DM 3.
Decode at 32k, mode-corrected kernels 8851 -> 8843 us a token (sparse attention +15% on the unpacking, merge -10%).
A QSA layer's token 2368 -> 1408 bytes (f16 indexer keys). Capacity at production's flags: 264,192 -> 340,352 tokens with one
sequence, and **416,320 with `--max-seqs 2`** (each request capped by `--ctx-size 300000`).

**Q8_0 MTP head**: Unsloth's shard 1 carries Qwen's 12-07 MTP weights as Q5_K; ggml-org's `mtp-Qwen4-35B-A3B-Q8_0.gguf` holds
them in Q8_0 (the head Ruby 2.0 ships). Grafted into our shard (home-lab `ai/llmx/graft_q8_head.py`, the hc down/inject split
kept). Decode ppl the same (no drafting), drafting identity; greedy code 512 tokens, two prompts: 140.2 -> 167.0 and 150.5 ->
153.1 tok/s (drafts kept 86/70/57% -> 82/70/57% and 81/63/44% -> 83/65/47%).

**`--max-seqs 2 --ctx-size 300000`** (KV8, Q8_0 head): greedy code and prose replies alone 159.0 / 112.2 tok/s; both at once
79.7 / 80.7 each, 157.6 tok/s together, texts identical to their runs alone.

## Inside one hcx call (stamps, one cold 1-row call; the device's wall clock is 25 MHz, 40 ns a tick)

| phase ends at (us from the first block's start) | median | last block |
|---|---:|---:|
| activations, down weights, y twin | 6.1 | 9.3 |
| down dots | 7.0 | 10.4 |
| grid barrier | 11.4 | 11.7 |
| low (every block: 8 partials a value, its twin) | 13.8 | 15.0 |
| up dots + chunk mix | 14.9 | 17.8 |

A plain cold read of the same 2.2 MB ends by 4.6 us. Without the activation loads the call is ~1.2 us shorter; without the
weight loads it is still 14.3 us back to back, and without both 14.4 us end to end: the call is a chain of dependent steps (loads,
y twin, dots, barrier, partials, low, up, mix), not bandwidth. Non-temporal weight loads changed nothing.

## Where a drafted cycle goes (rocprofv3 trace split at head calls, `segs.py`, 2026-12-06)

| ms a pass | plain (1 row) | verify (4 rows) |
|---|---:|---:|
| hc entry | 1.38 | 3.78 |
| dense Q8_0 | 1.93 | 2.71 |
| MoE (gate/up + down) | 2.27 | 6.18 |
| head | 0.60 | 0.71 |
| GDN delta | 0.46 | 1.07 |
| total | ~9.0 | 17.3 |

A draft step is ~0.9 ms. A 4-row verify is ~2x a plain pass, so 3 drafts pay only above ~1.3 kept a cycle; the server's
scheduler prices passes by rows and picks each cycle's depth for tokens a millisecond (`spec::draft_depths`), so `--draft-max`
is its cap. `llmx generate` uses the plain rest rule instead, which drafts at a loss on prose.

## Lessons

- Decode-path perplexity moves ~0.01-0.02 with any change of summation order: top-8 routing is discrete, so a last-bit change of
  a score near a tie picks another expert. Gate at 5.61 +- 0.02 and check a suspicious shift row by row (printf in a debug build).
- Bench decode after a short prompt hides attention: its cost grows with generated tokens to a ceiling at ~250 (attn.sh), where
  chat replies live. The server's own log line (`request: ... tok/s, ms a pass`) is the serving number; counting SSE chunks undercounts.
- Harness kernels that do not keep the GPU busy run at idle clocks: 2048 FMAs a wave measured as ~0.9 GHz. In decode the MI50 runs
  1800 MHz (dips to 1556) with HBM at 1000 MHz, power at its 178 W cap (the cap's maximum on this board); forcing the `high`
  performance level changed nothing. Straight-line code costs little: 29 KB of it ~2 us over a looped version.
- Compare like for like: rocprofv3 kernel durations of both kernels under the same conditions; back-to-back averages flatter.
- A wave's loads return in issue order: issue what the first computation needs first.
- `__syncthreads` waits for every outstanding load; `lds_sync` (port.h) waits for LDS only.
- A pointer to a register variable puts it in scratch; check `ScratchSize` in the `.s` of every build.
- gfx906 (ROCm's unaligned mode) runs unaligned dword/dwordx2 global loads correctly: a 2-byte aligned block format needs no 16-bit loads.
- A kernel with a grid barrier launched with more blocks than are resident hangs the GPU: run harnesses under `timeout`.
