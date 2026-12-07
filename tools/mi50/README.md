# tools/mi50: kernel work for Qwen4-35B-A3B on one MI50 (gfx906)

Branch `mi50-qwen4` of the llmx fork. Harnesses that compile one kernel file and time it outside the engine (seconds per
iteration instead of a 5-minute build), and the record of what was measured. Every engine change is gated on: decode-path
perplexity (`perplexity --per-token`, 4 x 1024 tokens, within rounding of the official build's 5.598), greedy text identical with
MTP drafting on and off, and tool calls through Open WebUI.

## The fork and upstream

`origin` (the fork's Forgejo remote) holds two branches: `main`, upstream llmx's main as it is, and `mi50-qwen4`,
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
