# tools/mi50/vm: the test VM's scripts

Copies of the scripts in `/home/user/llmx` on the test VM (one MI50, ROCm, Docker), which every measurement in `../README.md`
used. `sync.sh` runs on the workstation (rsync of this tree to the VM's `src/`, build directories and `prev*` kept); the rest run on
the VM. A build directory under `src/` (`build.sh build72`) holds one binary; `run.sh <dir>` runs it in the official runtime image.

| Script | Gate or measurement |
|---|---|
| `tg.sh <dir>` | pp512 / tg128 plain bench |
| `ppl.sh <dir>` | decode-path perplexity, 4 x 1024 tokens (5.61 +- 0.02; routing makes any change of sum order move it) |
| `spec.sh <dir>` (`DM`) | greedy text with drafting off and on must be identical |
| `gen.sh <dir> [env]` | deterministic drafted decode (greedy, draft 3, `LLMX_DRAFT_VOCAB=65536` unless env given; `LLMX_ENV2` adds one more) |
| `validate.sh <dir> [serve-only]` | all of the above plus the serving benchmark |
| `prof.sh <dir> [n]` (`P`, `KV`, `LLMX_ENV`) | rocprofv3 kernel stats and trace of a plain bench |
| `profgen.sh`, `profserve.sh` | the same for a drafted generate and for the server over one request |
| `../attn.sh <dir>` | sparse attention by generated tokens |
| `hc.sh` | compile a harness kernel module or host program, run it under a timeout |
