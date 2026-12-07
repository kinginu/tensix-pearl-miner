#!/bin/bash
# watchdog.sh STOPFILE HALTFILE: every second, creates STOPFILE (miners drain and close) if any ASIC with a hwmon entry
# exceeds PEARL_MAX_TEMP_C (default 85) or a chip's thermal trip count rises; records why in HALTFILE. Exits once
# STOPFILE exists. (Wormhole R chips have no hwmon: the miner itself stops on their firmware temperature.)
STOP=$1; HALT=$2
declare -A t0
LIM=$(( ${PEARL_MAX_TEMP_C:-85} * 1000 ))
for d in /sys/class/tenstorrent/tenstorrent!*; do t0[$d]=$(cat "$d/tt_therm_trip_count" 2>/dev/null); done
while [ ! -e "$STOP" ]; do
  for d in /sys/class/tenstorrent/tenstorrent!*; do
    T=$(cat "$d"/device/hwmon/hwmon*/temp1_input 2>/dev/null || echo 0); tr=$(cat "$d/tt_therm_trip_count" 2>/dev/null)
    if [ "$T" -gt "$LIM" ] || [ "$tr" != "${t0[$d]}" ]; then
      echo "$(date -u +%FT%TZ) ${d##*/} temp $T trip $tr (was ${t0[$d]})" >> "$HALT"; touch "$STOP"; fi
  done
  sleep 1
done
