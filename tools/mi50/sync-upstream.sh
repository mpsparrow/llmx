#!/bin/sh
# sync-upstream.sh: bring upstream llmx into the fork (run from the repo, on a clean mi50-qwen4).
#   remotes: upstream = a Forgejo mirror of upstream (the mirror of github.com/mxxm-t/llmx, read only), origin = the fork's Forgejo remote
#   1. origin's main becomes upstream's main, untouched (Forgejo: compare main...mi50-qwen4 is everything we changed)
#   2. upstream's main is merged into mi50-qwen4; on a conflict the merge stops for you to resolve
# Then build and run the gates (tools/mi50/vm: tg.sh, ppl.sh, spec.sh with DM 3 and 5, gen.sh) before pushing mi50-qwen4.
set -eu
[ "$(git rev-parse --abbrev-ref HEAD)" = mi50-qwen4 ] || { echo "check out mi50-qwen4 first"; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "commit or stash your changes first"; exit 1; }
git fetch upstream main
echo "upstream commits new to mi50-qwen4:"; git log --oneline mi50-qwen4..upstream/main
git push origin upstream/main:refs/heads/main
git merge --no-edit upstream/main -m "Merge upstream llmx main into mi50-qwen4"
echo "merged; build, run the gates, then: git push origin mi50-qwen4"
