# tools/mi50: kernel work for Qwen4-35B-A3B on one MI50 (gfx906)

Branch `mi50-qwen4` of the llmx fork. Harnesses that compile one kernel file and time it outside the engine (seconds per
iteration instead of a 5-minute build), and the record of what was measured. Every engine change is gated on: decode-path
perplexity (`perplexity --per-token`, 4 x 1024 tokens, within rounding of the official build's 5.598), greedy text identical with
MTP drafting on and off, and tool calls through Open WebUI.

## Harnesses

| File | What it does |
|---|---|
| `hcbench.cpp` + `hcx.gpu` | the hyper-connection entry (inject + mix) at 4 x 2048 streams, low rank 256: `time`, `check` (two kernels' outputs), `rowwise` (an N-row launch against N one-row launches, bit for bit); `HC_COLS`, `HC_NOBLK` |
| `calib.gpu` | calibration kernels: launch cost, a coalesced read of 2.2 MB, with and without a grid barrier |
| `moebench.cpp` + `moek.gpu` | an MoE step's routed gate/up rows (8 experts x 1024 x 2048, Q4_K / Q5_K) against a CPU dequantization; `MOE_SPREAD=1` reads 8 random experts of 256 |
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
| `llmx_rtx_route` | each router weight read once for up to 4 rows: 4 rows 18.7 -> 14.5 us, the same picks |
| draft head on the first `LLMX_DRAFT_VOCAB` rows | a 1-row head 781 -> 276 us at 65536 |

## Tried and left off (with why)

- **MoE gate/up (3 attempts).** lane_row on LDS-staged rows: 62-73 us (bank conflicts, spills). A 16-lane team on 16-byte chunks:
  77-103 us, then 26-28 us once a byte pointer into a register (scratch) and a non-inlined function (a stack) were removed. The
  group form (`mi50_k45.h`: 32 lanes a row, a lane a 32-byte nibble group with its header, no LDS): 24.8 us under rocprofv3 in
  the harness, 27 us in the model routed-only but 33 with the shared expert's 16 heavy blocks, against llmx's 28.5. A load-only
  kernel of the same pattern needs ~20 us, so a perfect kernel saves ~0.3 ms a token. Opt-in removed in the upstream merge.
- **GSQ-RCO IQ3_XXS model.** +2% perplexity, 62 vs 65 tok/s in llama.cpp, and llmx faults on the file (upstream's too).

## Lessons

- Compare like for like: rocprofv3 kernel durations of both kernels under the same conditions; back-to-back averages flatter.
- A wave's loads return in issue order: issue what the first computation needs first.
- `__syncthreads` waits for every outstanding load; `lds_sync` (port.h) waits for LDS only.
- A pointer to a register variable puts it in scratch; check `ScratchSize` in the `.s` of every build.
- A kernel with a grid barrier launched with more blocks than are resident hangs the GPU: run harnesses under `timeout`.
