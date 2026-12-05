#!/bin/bash
# Grid configuration sweep at 8 x 7 (m 8192, P 16): hash split (LBH leaders, PEARL_NBH others), A transfer size G,
# ring depth, panel reloads, pacing; PEARL_NOHASH=1 removes BLAKE3 (diagnostics).
cd "$(dirname "$0")/.." || exit 1; ROOT=$(cd .. && pwd); mkdir -p logs/miner; L=logs/miner/sweep_grid_cfg.log
# mrun ARGS: the offline driver on Wormhole chip TT_CHIP (default 0); output to RUN_LOG.
mrun() { PEARL_ARCH=wormhole "$ROOT/miner/pearl-miner" offline "${TT_CHIP:-0}" "$@" > "${RUN_LOG:-/dev/null}" 2>&1; }
# shellcheck disable=SC2163
run() { tag=$1; shift; (export "$@" RUN_LOG=logs/miner/t9_run.log TMO=600 PB_DISPATCH_ETH=0; mrun --mode timing --m 8192 --panels 16 --passes 5 --tag t9_$tag --logdir logs/miner/diag $T9ARGS) > /dev/null || exit 1
  "${PEARL_PY:-$ROOT/.venv/bin/python}" -c "
import json; r=[json.loads(l) for l in open('logs/miner/diag/t9_$tag.jsonl') if '\"timing\"' in l][-3:]
d=sum(x['dev_TMACs'] for x in r)/3; print('$tag $T9ARGS $*', 'dev_TMACs %.2f per core %.3f'%(d, d/56))" | tee -a $L; }
T9ARGS="--lbh 2" run nbh2 PEARL_NBH=2
T9ARGS="--lbh 2" run nbh3 PEARL_NBH=3
T9ARGS="--lbh 3" run nbh3l3 PEARL_NBH=3
T9ARGS="--lbh 2 --g 8" run g8 PEARL_NBH=2
T9ARGS="--lbh 2 --g 2 --ring 8" run g2 PEARL_NBH=2
T9ARGS="--lbh 2 --g 8" run g8nh PEARL_NBH=2 PEARL_NOHASH=1 TT_METAL_CACHE=$PWD/.jitcache_nohash
T9ARGS="--lbh 2 --g 8" run g8n3 PEARL_NBH=3
T9ARGS="--lbh 2 --g 8 --ring 4" run g8d4 PEARL_NBH=2
T9ARGS="--lbh 2 --g 8 --norel" run g8norel PEARL_NBH=2
T9ARGS="--lbh 2 --g 8 --pace 0" run g8pace0 PEARL_NBH=2
T9ARGS="--lbh 1 --g 8" run g8l1 PEARL_NBH=2
