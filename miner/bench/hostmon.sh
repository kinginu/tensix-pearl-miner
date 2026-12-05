#!/bin/bash
# hostmon.sh OUT STOPFILE: every 2 s, host CPU jiffies (/proc/stat), MemAvailable, load average, until STOPFILE exists.
OUT=$1; STOP=$2
while [ ! -e "$STOP" ]; do
  echo "$(date +%s) $(head -1 /proc/stat | cut -d' ' -f3-) $(awk '/MemAvailable/{print $2}' /proc/meminfo) $(cut -d' ' -f1 /proc/loadavg)"
  sleep 2
done > "$OUT"
