#!/bin/sh
# sync.sh (SSHPASS: the VM password): copy the local llmx tree (~/Repos/llmx-gfx906) to the VM's /home/user/llmx/src, build dirs and .git left out
cd ~/Repos/llmx-gfx906 && nix shell nixpkgs#rsync nixpkgs#sshpass -c sh -c 'rsync -a --delete --exclude "/build/" --exclude "/build-*/" --exclude "/build[0-9a-z]*/" --exclude "/build*.log" --exclude "/prev*/" --exclude .git -e "sshpass -e ssh -o StrictHostKeyChecking=no" ./ user@<test-vm>:/home/user/llmx/src/'
