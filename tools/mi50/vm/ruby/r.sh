#!/bin/sh
# r.sh <cmd> args: run inside the Ruby image with the Q8_0 engram table (RENV: extra docker args)
exec docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --group-add $(getent group render | cut -d: -f3) \
  --security-opt seccomp=unconfined --ulimit memlock=-1 -v /home/user/models/ruby:/models:ro -v /home/user/ruby:/work \
  $RENV ghcr.io/g0ldd1/ruby-gfx906:latest "$@"
