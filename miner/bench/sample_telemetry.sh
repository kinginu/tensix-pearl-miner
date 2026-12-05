#!/bin/bash
# sample_telemetry.sh CHIP SECONDS OUT: samples one chip's KMD telemetry (sysfs, read-only) every 0.1 s.
# Row: unix_time aiclk_MHz vcore_power_uW current_mA vcore_mV asic_temp_mC.
d="/sys/class/tenstorrent/tenstorrent!$1"; h=$(echo "$d"/device/hwmon/hwmon*)
end=$(( $(date +%s) + $2 ))
while [ "$(date +%s)" -lt $end ]; do
  echo "$(date +%s.%N | cut -c1-14) $(cat "$d/tt_aiclk") $(cat "$h/power1_input") $(cat "$h/curr1_input") $(cat "$h/in0_input") $(cat "$h/temp1_input")"
  sleep 0.1
done > "$3"
