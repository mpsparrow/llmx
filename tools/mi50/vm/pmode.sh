#!/bin/sh
# pmode.sh <build> <rounds> <modes...>: interleaved power-level A/B of pp512 / tg128 (root via sudo), back to `high` at the end.
# Modes: auto | high | manual | pin (manual, fclk 7, mclk 2) | pinf (manual, fclk 7) | pinm (manual, mclk 2) | pinsclk (pin, sclk 8).
b=$1; r=$2; shift 2
D=/sys/class/drm/card1/device
setm() { case $1 in
  auto|high) sudo sh -c "echo $1 > $D/power_dpm_force_performance_level" ;;
  pin) sudo sh -c "echo manual > $D/power_dpm_force_performance_level; echo 7 > $D/pp_dpm_fclk; echo 2 > $D/pp_dpm_mclk" ;;
  pinf) sudo sh -c "echo manual > $D/power_dpm_force_performance_level; echo 7 > $D/pp_dpm_fclk" ;;
  pinm) sudo sh -c "echo manual > $D/power_dpm_force_performance_level; echo 2 > $D/pp_dpm_mclk" ;;
  manual) sudo sh -c "echo manual > $D/power_dpm_force_performance_level" ;;
  pinsclk) sudo sh -c "echo manual > $D/power_dpm_force_performance_level; echo 7 > $D/pp_dpm_fclk; echo 2 > $D/pp_dpm_mclk; echo 8 > $D/pp_dpm_sclk" ;;
  esac; }
for i in $(seq $r); do for m in "$@"; do
  setm $m; sleep 2
  a=$(cd /home/user/llmx && ./tg.sh $b | awk "{print \$3}" | tr "\n" " ")
  echo "$i $m pp512/tg128 $a fclk $(grep "\*" $D/pp_dpm_fclk | tr -d "\n")"
done; done
setm high
