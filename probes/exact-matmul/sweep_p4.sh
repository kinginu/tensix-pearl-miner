#!/bin/bash
# P4: full-chip throughput and full-output exactness of every configuration found exact on one core, plus controls.
DIR=$(cd "$(dirname "$0")" && pwd); mkdir -p $DIR/logs; L=$DIR/logs/p4.log
G="--m 8192 --n 8192 --reps 5 --timeout 300"
g() { $DIR/gone.sh "$@" || { echo "stop: rc $?"; exit 1; }; }
t() { tag=$1; shift; RUN_LOG=$DIR/logs/last_grid.log TMO=600 $DIR/run.sh $DIR/grid/build/grid "$@" | grep ^res | sed "s/^/$tag | /" | tee -a $L || exit 1; }
g P4_63_bf16_bfp8_hifi2 $L $G --k 2048 --fmta bf16 --fmtb bfp8 --fid 2 --range 63
g P4_63_bf16_bf16_hifi2 $L $G --k 2048 --fmta bf16 --fmtb bf16 --fid 2 --range 63
g P4_63_bfp8_bfp8_hifi2 $L $G --k 2048 --fmta bfp8 --fmtb bfp8 --fid 2 --range 63
g P4_63_bf16_bfp8_hifi2_K4096 $L $G --k 4096 --fmta bf16 --fmtb bfp8 --fid 2 --range 63
g P4_63max_bf16_bfp8_hifi2_K4096 $L $G --k 4096 --fmta bf16 --fmtb bfp8 --fid 2 --range 63 --pattern max
g P4_63_bf16_bfp8_hifi2_kb4 $L $G --k 2048 --fmta bf16 --fmtb bfp8 --fid 2 --range 63 --kb 4
g P4_63_bf16_bfp8_hifi2_K4096_kb4 $L $G --k 4096 --fmta bf16 --fmtb bfp8 --fid 2 --range 63 --kb 4
g P4_127_split_bf16_bfp8_lofi $L $G --k 2048 --fmta bf16 --fmtb bfp8 --fid 1 --range 127 --split
g P4_127_split_bfp8_bfp8_lofi $L $G --k 2048 --fmta bfp8 --fmtb bfp8 --fid 1 --range 127 --split
g P4_127_int8_hifi4 $L $G --k 2048 --fmta int8 --fmtb int8 --fid 4 --range 127
g P4_127_int8_hifi4_K4096 $L $G --k 4096 --fmta int8 --fmtb int8 --fid 4 --range 127
g CTRL_P4_perturb $L $G --k 2048 --fmta bf16 --fmtb bfp8 --fid 2 --range 63 --perturb
g CTRL_P4_127_hifi2 $L $G --k 2048 --fmta bf16 --fmtb bfp8 --fid 2 --range 127
g CTRL_P4_int8_hifi2 $L $G --k 2048 --fmta int8 --fmtb int8 --fid 2 --range 127
# compute alone (no data movement, garbage data): the FPU-side ceiling of each configuration
t NODM_63_hifi2 $G --k 2048 --fmta bf16 --fmtb bfp8 --fid 2 --mode nodm
t NODM_63_hifi2_kb4 $G --k 2048 --fmta bf16 --fmtb bfp8 --fid 2 --mode nodm --kb 4
t NODM_127_split_lofi $G --k 2048 --fmta bf16 --fmtb bfp8 --fid 1 --split --mode nodm
t NODM_127_int8_hifi4 $G --k 2048 --fmta int8 --fmtb int8 --fid 4 --mode nodm
t NOOUT_63_hifi2 $G --k 2048 --fmta bf16 --fmtb bfp8 --fid 2 --mode noout
