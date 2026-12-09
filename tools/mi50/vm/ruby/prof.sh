#!/bin/sh
# prof.sh <mtp depth> <tag> [prompt]: rocprofv3 kernel stats of a Ruby g9-gen greedy run, 256 tokens (a new dir a run)
d=$1; t=$2; p=${3:-"Write a complete Python implementation of a red-black tree with insertion and deletion."}
out=/home/user/ruby/prof/$t-$(date +%s); mkdir -p $out
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --group-add $(getent group render | cut -d: -f3) \
  --security-opt seccomp=unconfined --ulimit memlock=-1 -v /home/user/models/ruby:/models:ro -v $out:/out -w /out $RENV \
  --entrypoint sh ghcr.io/g0ldd1/ruby-gfx906:latest -c "rocprofv3 --kernel-trace --stats -d /out -o run --output-format csv -- g9-gen /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -p \"$p\" --temp 0 -n 256 --mtp $d > /out/gen.txt 2>&1; chmod -R a+rwX /out"
grep -E "decode|mtp depth" $out/gen.txt
python3 /home/user/ruby/kstat2.py $(find $out -name "*kernel_stats.csv" | head -1) 40
