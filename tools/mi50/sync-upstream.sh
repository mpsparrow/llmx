#!/bin/sh
# sync-upstream.sh: merge upstream llmx's main into the fork's main (run from the repo, on a clean main).
#   remotes: upstream = a mirror of github.com/mxxm-t/llmx (read only), origin = the fork
# On a conflict the merge stops for you to resolve. Then build and run the gates (tools/mi50/vm: ppl.sh, spec.sh with DM 3,
# ppl_prompt.sh, a tool call through the server) before pushing main.
set -eu
[ "$(git rev-parse --abbrev-ref HEAD)" = main ] || { echo "check out main first"; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "commit or stash your changes first"; exit 1; }
git fetch upstream main
echo "upstream commits new to main:"; git log --oneline main..upstream/main
git merge --no-edit upstream/main -m "Merge upstream llmx main"
echo "merged; build, run the gates, then: git push origin main"
