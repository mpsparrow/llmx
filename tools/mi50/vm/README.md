# tools/mi50/vm: the test VM's scripts

Copies of the scripts in `/home/user/llmx` on the test VM (one MI50, ROCm, Docker), which the measurements in `../README.md`
used. `sync.sh` runs on the workstation (rsync of this tree to the VM's `src/`, build directories kept); the rest run on the VM.
`build.sh <dir>` builds one binary under `src/<dir>` in the `Dockerfile.build` image; `run.sh <dir>` runs it in the official
runtime image (`LLMX_ENV` .. `LLMX_ENV5`: extra environment, `LLMX_MODELS`: the model folder under `/home/user/models`).

| Script | Gate or measurement |
|---|---|
| `ppl.sh <dir>` | decode-path perplexity, 4 x 1024 tokens (any change of summation order moves it ±0.02: top-8 routing) |
| `ppl_prompt.sh <dir> <ctx> <windows>` | prompt-path perplexity |
| `spec.sh <dir>` (`DM`) | greedy text with drafting off and on must be identical |
| `spect.sh <dir> [seed]` | the same sampled (temperature 0.8, top-k 40, top-p 0.95): off, argmax drafts and coupled drafts |
| `gen.sh <dir> [env]` | deterministic drafted decode: tok/s and drafts kept |
| `tg.sh <dir>`, `ab.sh <rounds> <variant>...` | pp512 / tg128, interleaved A/B with per-mode medians (decode is bimodal per process) |
| `prof.sh <dir> [n]`, `longprof.sh <dir> <depth>` | rocprofv3 kernel stats of a plain decode, short or after a long history |
| `cmp_prof.py <a.csv> <b.csv>`, `tail_kern.py` | per-kernel decode comparison with the mode factor divided out; a trace's decode kernels |
| `cap2.sh <dir> <ubatch> [flags]` | the server's KV capacity at production's flags (`LLMX_FIT_REPORT` parts) |
| `serve4.sh <dir> [flags]` | the production serve command on port 11436 |
| `cmpbench.py`, `deep.py`, `toolloop.py` | served benchmarks: short replies and prompts, a reply after a long conversation, a tool loop |
