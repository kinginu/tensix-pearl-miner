#!/bin/bash
# sample_telemetry.sh SECONDS OUT [PCI ids]: samples the KMD hwmon telemetry (read-only sysfs) of the given n300
# boards (default 0) every 0.2 s: time, then per board power (uW), current (mA), vcore (mV), ASIC temp (mC).
# Only the MMIO (L) chip of each board has a hwmon entry; tt_aiclk reads 0 on this KMD. With STOP=FILE set, a
# reading above 85 C creates FILE (the miner's --stop-file: drain and close cleanly).
ids=${3:-0}; end=$(( $(date +%s) + $1 ))
while [ "$(date +%s)" -lt "$end" ]; do
  line="$(date +%s.%N | cut -c1-14)"
  for i in $(echo $ids | tr , ' '); do
    h=$(ls -d "/sys/class/tenstorrent/tenstorrent!$i"/device/hwmon/hwmon* | head -1)
    t=$(cat "$h"/temp1_input)
    line="$line $(cat $h/power1_input) $(cat $h/curr1_input) $(cat $h/in0_input) $t"
    [ -n "$STOP" ] && [ "$t" -gt 85000 ] && touch "$STOP"
  done
  echo "$line"
  sleep 0.2
done >> $2
