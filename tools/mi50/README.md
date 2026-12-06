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
| `moebench.cpp` + `moek.gpu` + `mi50_k45.h` | an MoE step's routed gate/up rows (8 experts x 1024 x 2048, Q4_K / Q5_K) against a CPU dequantization; `MOE_SPREAD=1` reads 8 random experts of 256 |
| `headbench.cpp` + `headk.gpu` | Q6_K rows at 2048 wide against the int8 twin (the LM head's 248320 rows): time, a CPU check, and `HB_BITS` (every column of an N-column run against the 1-column kernel, bit for bit) |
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
| draft head on the first `LLMX_DRAFT_VOCAB` rows | a 1-row head 781 -> 276 us at 65536 |

## Tried and left off (with why)

- **MoE gate/up (3 attempts).** lane_row on LDS-staged rows: 62-73 us (bank conflicts, spills). A 16-lane team on 16-byte chunks:
  77-103 us, then 26-28 us once a byte pointer into a register (scratch) and a non-inlined function (a stack) were removed. The
  group form (`mi50_k45.h`: 32 lanes a row, a lane a 32-byte nibble group with its header, no LDS): 24.8 us under rocprofv3 in
  the harness, 27 us in the model routed-only but 33 with the shared expert's 16 heavy blocks, against llmx's 28.5. A load-only
  kernel of the same pattern needs ~20 us, so a perfect kernel saves ~0.3 ms a token. Removed from the engine (the header lives here for moebench).
- **GSQ-RCO IQ3_XXS model.** +2% perplexity, 62 vs 65 tok/s in llama.cpp, and llmx faults on the file (upstream's too).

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

- Compare like for like: rocprofv3 kernel durations of both kernels under the same conditions; back-to-back averages flatter.
- A wave's loads return in issue order: issue what the first computation needs first.
- `__syncthreads` waits for every outstanding load; `lds_sync` (port.h) waits for LDS only.
- A pointer to a register variable puts it in scratch; check `ScratchSize` in the `.s` of every build.
- gfx906 (ROCm's unaligned mode) runs unaligned dword/dwordx2 global loads correctly: a 2-byte aligned block format needs no 16-bit loads.
- A kernel with a grid barrier launched with more blocks than are resident hangs the GPU: run harnesses under `timeout`.
