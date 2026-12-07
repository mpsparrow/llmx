#!/bin/sh
# res.sh <build> <module> <kernel regex>: register / scratch / LDS of kernels in a built module
cd /home/user/llmx/src/$1/generated/rocm && docker run --rm --entrypoint sh -v $PWD:/w -w /w mixa3607/rocm-gfx906:10.1-complete-20261018172427 -c "B=/opt/rocm/llvm/bin; T=\$(\$B/clang-offload-bundler --list --type=o --input=$2.hipfb | grep gfx906 | head -1); \$B/clang-offload-bundler --unbundle --type=o --targets=\$T --input=$2.hipfb --output=/tmp/f.co && \$B/llvm-readelf --notes /tmp/f.co" | python3 -c "
import sys,re
txt=sys.stdin.read()
for blk in txt.split('  - .args:')[1:]:
    m=re.search(r'\.name:\s+(\S+)',blk)
    if not m or not re.search(sys.argv[1], m.group(1)): continue
    g=lambda k: (re.search(r'\.'+k+r':\s+(\d+)',blk) or [0,'?'])[1]
    print(f'{m.group(1):44} vgpr {g(\"vgpr_count\"):>4} scratch {g(\"private_segment_fixed_size\"):>5} lds {g(\"group_segment_fixed_size\"):>6}')
" "$3"
