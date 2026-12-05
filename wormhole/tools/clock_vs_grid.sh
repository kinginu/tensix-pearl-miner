#!/bin/bash
# Effective clock (device ticks per host second) and rate vs active sub-grid (PB_GRID_NX x PB_GRID_NY), chip TT_CHIP.
cd "$(dirname "$0")/.." || exit 1; ROOT=$(cd .. && pwd); mkdir -p logs/miner; L=logs/miner/clock_vs_grid.log
# mrun ARGS: the offline driver on Wormhole chip TT_CHIP (default 0); output to RUN_LOG.
mrun() { PEARL_ARCH=wormhole "$ROOT/miner/pearl-miner" offline "${TT_CHIP:-0}" "$@" > "${RUN_LOG:-/dev/null}" 2>&1; }
for g in 1x1 2x2 4x4 8x4 8x7; do   # Tensix dispatch, as measured
  PB_GRID_NX=${g%x*} PB_GRID_NY=${g#*x} PEARL_NCORES=0 RUN_LOG=logs/miner/clk_run.log TMO=300 PB_DISPATCH_ETH=0 mrun --mode timing --m 4096 --panels 8 --passes 12 --tag clk_$g --logdir logs/miner/clk >/dev/null || exit 1
  "${PEARL_PY:-$ROOT/.venv/bin/python}" - $g <<'PY'
import json, sys
g = sys.argv[1]
r = [json.loads(l) for l in open(f"logs/miner/clk/clk_{g}.jsonl") if '"timing"' in l][-8:]
dev = sum(x["dev_us"] + (x["dev_gap_us"] or 0) for x in r[1:]); host = sum(x["host_interval_us"] for x in r[1:])
print(f"grid {g}: ticks/host = {1000 * dev / host:.0f} MHz, dev_TMACs {r[-1]['dev_TMACs']:.2f}, host_TMACs {sum(x['host_TMACs'] for x in r[1:]) / len(r[1:]):.2f}")
PY
done | tee -a $L
