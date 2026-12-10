#!/bin/sh
# longprof.sh <build> <depth> [env]: rocprofv3 kernel stats of plain decode (128 tokens) after <depth> tokens of history (bench --depth)
b=$1; dp=$2; e=${3:-LLMX_DUMMY=1}
out=/home/user/llmx/prof/long-$b-$dp-$(date +%s); mkdir -p $out
docker run --rm -e $e ${E2:+-e $E2} ${E3:+-e $E3} --device /dev/kfd --device /dev/dri --group-add 44 --group-add 993 --ulimit memlock=-1 \
  -v /home/user/models/llmx:/models:ro -v /home/user/llmx/src/$b/llmx:/usr/local/bin/llmx:ro -v $out:/out -w /out \
  mixa3607/rocm-gfx906:10.1-complete-20261018172427 \
  sh -c "rocprofv3 --kernel-trace --stats -d /out -o run --output-format csv -- llmx bench --model /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --device rocm:0 --dtype int8 --lookup-storage file --kv-tokens $((dp + 4096)) --ubatch 1536 --depth $dp --p 1 --n 128 --r 1 >/out/bench.txt 2>&1; chmod -R a+rwX /out"
grep -E "^bench:" $out/bench.txt
python3 /home/user/llmx/tail_kern.py $(find $out -name "*kernel_trace.csv" | head -1) llmx_q8_0_tile8_tall 40
