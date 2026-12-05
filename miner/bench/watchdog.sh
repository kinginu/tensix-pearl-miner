#!/bin/bash
# watchdog.sh STOPFILE HALTFILE: every second, creates STOPFILE (miners drain and close) if any ASIC exceeds 85 C or a
# chip's thermal trip count rises; records why in HALTFILE. Exits once STOPFILE exists.
STOP=$1; HALT=$2
declare -A t0
for d in /sys/class/tenstorrent/tenstorrent!*; do t0[$d]=$(cat "$d/tt_therm_trip_count"); done
while [ ! -e "$STOP" ]; do
  for d in /sys/class/tenstorrent/tenstorrent!*; do
    T=$(cat "$d"/device/hwmon/hwmon*/temp1_input); tr=$(cat "$d/tt_therm_trip_count")
    if [ "$T" -gt 85000 ] || [ "$tr" != "${t0[$d]}" ]; then
      echo "$(date -u +%FT%TZ) ${d##*/} temp $T trip $tr (was ${t0[$d]})" >> "$HALT"; touch "$STOP"; fi
  done
  sleep 1
done
