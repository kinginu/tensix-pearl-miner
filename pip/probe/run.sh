#!/bin/bash
# run.sh MODE ARGS...: runs the probe binary on chip 0 (MODE=si) or on ttsim (MODE=sim, SIM=path to libttsim.so).
# Silicon: refuses to start if anything but the power monitor holds any /dev/tenstorrent node or a miner/probe runs;
# on timeout sends SIGINT, never SIGKILL. Private JIT caches under pip/probe/.
P=$(cd "$(dirname "$0")" && pwd)
mode=$1; shift
export TT_METAL_HOME=${TT_METAL_HOME:?set TT_METAL_HOME to the tt-metal tree} TT_METAL_RUNTIME_ROOT=${TT_METAL_RUNTIME_ROOT:-$TT_METAL_HOME}
export PROBE_HOME=$P
if [ "$mode" = sim ]; then
  export TT_METAL_SIMULATOR=${SIM:?set SIM to libttsim.so} TT_METAL_DISABLE_SFPLOADMACRO=1
  export TT_METAL_SLOW_DISPATCH_MODE=1
  export TT_METAL_CACHE=${TT_METAL_CACHE:-$P/.jitcache_sim}
  unset TT_VISIBLE_DEVICES
elif [ "$mode" = si ]; then
  export TT_VISIBLE_DEVICES=0 TT_DEV=0
  export TT_MESH_GRAPH_DESC_PATH=$TT_METAL_HOME/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto
  export TT_METAL_CACHE=${TT_METAL_CACHE:-$P/.jitcache_si}
  unset TT_METAL_SIMULATOR
  for dev in /dev/tenstorrent/[0-9]*; do
    for p in $(fuser $dev 2>/dev/null); do
      p=${p//[^0-9]/}
      if ! grep -q tt_power_monitor /proc/$p/cmdline 2>/dev/null; then echo "DEVICE BUSY: $dev pid $p"; ps -o pid,args -p $p; exit 99; fi
    done
  done
  anc=" "; q=$$; while [ "$q" -gt 1 ]; do anc+="$q "; q=$(ps -o ppid= -p $q | tr -d ' '); done
  busy=$(pgrep -af 'miner\.py|/build/probe|pytest|tt-smi|_sweep\.sh|power_run' | grep -v -e pip/probe/run.sh -e pgrep |
    while read -r pid rest; do [[ "$anc" == *" $pid "* ]] || echo "$pid $rest"; done)
  if [ -n "$busy" ]; then echo "DEVICE BUSY (processes):"; echo "$busy"; exit 99; fi
else
  echo "mode must be sim or si"; exit 2
fi
LOG=${RUN_LOG:-/tmp/pip_run.log}
timeout -s INT ${TMO:-120} "$@" > $LOG 2>&1
rc=$?
grep -E "^res|^cfg|error:|TIMEOUT|FATAL|what\(\)|bad blocking|short read|bad .*meta" $LOG | head -20
[ $rc -ne 0 ] && echo "rc $rc (log $LOG)"
exit $rc
