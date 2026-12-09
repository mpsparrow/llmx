#!/bin/sh
# spect.sh <build> [seed]: sampled generate (temp 0.8, top-k 40, top-p 0.95, 512 tokens) with the drafter off, embedded (argmax
# drafts) and embedded with coupled drafts (LLMX_DRAFT_COUPLE): the three texts must match; prints each one's tg
b=$1; seed=${2:-7}
P="Write a complete Python implementation of a red-black tree with insertion, deletion and an in-order iterator."
for v in off arg couple; do
  d=embedded; e=LLMX_DUMMY=1
  [ $v = off ] && d=off
  [ $v = couple ] && e=LLMX_DRAFT_COUPLE=1
  extra=""; [ $d = embedded ] && extra="--draft-max ${DM:-3}"
  LLMX_ENV=$e LLMX_ENV2=LLMX_PROFILE=MI50 LLMX_ENV3=LLMX_LV4=1 LLMX_ENV4=LLMX_DRAFT_RANK=/home/user/models/llmx-draft-rank.bin LLMX_ENV5=LLMX_DRAFT_VOCAB=65536 \
    /home/user/llmx/run.sh $b generate /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf "$P" --chat --temp 0.8 --topk 40 --topp 0.95 --seed $seed -n 512 \
    --device rocm:0 --dtype int8 --lookup-storage file --kv-tokens 4096 --drafter $d $extra 2>/dev/null > /tmp/spect_$v.txt
  grep -vE "^(pp|tg):" /tmp/spect_$v.txt > /tmp/spect_${v}_text.txt
  echo "$v: $(md5sum < /tmp/spect_${v}_text.txt | cut -c1-12) $(grep -E '^tg:' /tmp/spect_$v.txt)"
done
