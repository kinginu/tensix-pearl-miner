#!/bin/bash
# telemetry.sh OUT STOPFILE [PERIOD]: read-only KMD sysfs sampler for every chip until STOPFILE exists.
# Row: unix_time, then per chip aiclk_MHz vcore_power_uW current_mA vcore_mV asic_temp_mC therm_trip_count.
OUT=$1; STOP=$2; PER=${3:-0.2}
DEVS=(/sys/class/tenstorrent/tenstorrent!*)
while [ ! -e "$STOP" ]; do
  l="$(date +%s.%N | cut -c1-14)"
  for d in "${DEVS[@]}"; do h=$(echo "$d"/device/hwmon/hwmon*)
    l="$l $(cat "$d/tt_aiclk") $(cat "$h/power1_input") $(cat "$h/curr1_input") $(cat "$h/in0_input") $(cat "$h/temp1_input") $(cat "$d/tt_therm_trip_count")"
  done
  echo "$l"; sleep "$PER"
done > "$OUT"
