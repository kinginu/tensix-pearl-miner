#!/bin/bash
# telemetry.sh OUT STOPFILE [PERIOD]: read-only KMD sysfs sampler for every chip until STOPFILE exists.
# Row: unix_time, then per PCIe device aiclk_MHz vcore_power_uW current_mA vcore_mV asic_temp_mC therm_trip_count
# ("-" where the driver has no such file: Wormhole has no trip counter and reports aiclk 0; its R chips have no hwmon).
OUT=$1; STOP=$2; PER=${3:-0.2}
DEVS=(/sys/class/tenstorrent/tenstorrent!*)
while [ ! -e "$STOP" ]; do
  l="$(date +%s.%N | cut -c1-14)"
  for d in "${DEVS[@]}"; do h=$(echo "$d"/device/hwmon/hwmon*)
    for f in "$d/tt_aiclk" "$h/power1_input" "$h/curr1_input" "$h/in0_input" "$h/temp1_input" "$d/tt_therm_trip_count"; do
      l="$l $(cat "$f" 2>/dev/null || echo -)"; done
  done
  echo "$l"; sleep "$PER"
done > "$OUT"
