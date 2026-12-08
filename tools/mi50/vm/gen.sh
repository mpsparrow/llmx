#!/bin/sh
# gen.sh <build dir> [env] (DM: draft-max, 3; LLMX_MODELS: model dir): deterministic drafted decode with production's drafting (greedy, draft 3, LLMX_DRAFT_VOCAB=65536):
# a prose and a code prompt, 384 tokens each, twice; prints tok/s and drafts kept. Same text for every correct build, so the
# acceptance is the same and only the kernels differ (llmxbench's sampled runs vary in acceptance run to run).
b=$1; e=${2:-LLMX_DRAFT_VOCAB=65536}
for p in "Write a detailed paragraph about the history of lighthouses and how their keepers lived." \
         "Write a Python class implementing an LRU cache with get, put, and a method to resize the capacity. Include type hints and docstrings."; do
  for i in 1 2; do
    LLMX_ENV="$e" /home/user/llmx/run.sh $b generate /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf "$p" --chat --temp 0 -n 384 \
      --device rocm:0 --dtype int8 --lookup-storage file --kv-tokens 4096 --drafter embedded --draft-max ${DM:-3} --verbose 2>&1 | grep -E "^tg:|drafts kept" | tr '\n' ' '; echo
  done
done
