#!/bin/sh
# mtp.sh [build] (default build76): the 2026-12-07 official MTP update (Unsloth's re-released UD-Q4_K_XL shard 1, new blk.40
# weights, same layout) against the previous file. Old files in ~/models/llmx, new in ~/models/$NEW (default llmx-mtp1207).
# Gates on the new file, then drafted greedy decode interleaved old/new (per-process HBM clock mode varies; drafts kept is
# deterministic), deeper drafts on the new file, and the served benchmark at production's settings.
b=${1:-build76}; NEW=${NEW:-llmx-mtp1207}
cd /home/user/llmx
T() { t=$1; shift; timeout $t "$@" 2>&1; }
cleanup() { docker rm -f llmxt >/dev/null 2>&1; }
trap cleanup EXIT INT TERM
echo "== gates on $NEW ($b)"
echo "decode ppl old: $(T 900 ./ppl.sh $b | tail -1)"
echo "decode ppl new: $(LLMX_MODELS=$NEW T 900 ./ppl.sh $b | tail -1)"
for d in 3 5; do echo "spec new DM=$d: $(LLMX_MODELS=$NEW LLMX_ENV=LLMX_DRAFT_VOCAB=65536 DM=$d T 600 ./spec.sh $b | tail -1 | cut -c1-80)"; done
echo "== drafted greedy decode (prose x2, code x2 per line), interleaved"
for i in 1 2; do
  for v in llmx:3 $NEW:3 $NEW:4 $NEW:5; do
    m=${v%%:*}; dm=${v#*:}
    echo "-- $i $m DM=$dm"; LLMX_MODELS=$m DM=$dm T 900 ./gen.sh $b
  done
done
echo "== served (draft-max 3 and 4, ubatch 1536, LLMX_DRAFT_VOCAB=65536)"
sed -e "s/--draft-max 2/--draft-max \${DM:-3}/" -e "s/--ubatch 512/--ubatch \${UB:-1536}/" serve.sh > serve3.sh; chmod +x serve3.sh
for v in llmx:3 $NEW:3 $NEW:4 llmx:3 $NEW:3; do
  m=${v%%:*}; dm=${v#*:}
  echo "===== $m draft-max $dm"
  LLMX_MODELS=$m DM=$dm LLMX_ENV=LLMX_DRAFT_VOCAB=65536 T 600 ./serve3.sh $b || { echo "serve failed"; continue; }
  T 1500 python3 /home/user/bench/llmxbench.py http://127.0.0.1:11436 x 5 | sed -n 2p
  docker logs llmxt 2>&1 | grep -E "draft|accept" | tail -2
  docker rm -f llmxt >/dev/null 2>&1
done
echo done
