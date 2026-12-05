#!/bin/bash
# WH P1 (port of probes/exact-matmul/sweep_p1.sh): exactness of bf16 / bfp8 inputs, fp32 DST, HiFi2, over shapes, K and data patterns; plus must-fail controls.
WH=$(cd "$(dirname "$0")/.." && pwd); mkdir -p "$WH/logs"; L=$WH/logs/p1.log; : > $L
for fmt in bf16 bfp8; do
  for pat in rand max mixed alt small; do
    for mt in 1 2 4; do
      for kt in 1 4 32 64 128; do
        kb=4; [ $kt -lt 4 ] && kb=1
        $WH/exact-matmul/one.sh P1 $L --fmt $fmt --fid 2 --pattern $pat --range 63 --mt $mt --nt $mt --kt $kt --kb $kb --seed $kt || exit
      done
    done
  done
done
# controls (must fail)
for kt in 4 64 128; do
  for fid in 2 4; do $WH/exact-matmul/one.sh CTRL127 $L --fmt bf16 --fid $fid --range 127 --mt 2 --nt 2 --kt $kt || exit; done
  $WH/exact-matmul/one.sh CTRL127bfp8 $L --fmt bfp8 --fid 2 --range 127 --mt 2 --nt 2 --kt $kt || exit
  $WH/exact-matmul/one.sh CTRL_LOFI63 $L --fmt bf16 --fid 1 --range 63 --mt 2 --nt 2 --kt $kt || exit
  $WH/exact-matmul/one.sh CTRL_PERTURB $L --fmt bf16 --fid 2 --range 63 --mt 2 --nt 2 --kt $kt --perturb || exit
  $WH/exact-matmul/one.sh CTRL_PERTURB $L --fmt bfp8 --fid 2 --range 63 --mt 2 --nt 2 --kt $kt --perturb || exit
done
for pat in max mixed alt small; do
  $WH/exact-matmul/one.sh CTRL127 $L --fmt bf16 --fid 2 --range 127 --pattern $pat --mt 2 --nt 2 --kt 64 || exit
  $WH/exact-matmul/one.sh CTRL_LOFI63 $L --fmt bf16 --fid 1 --range 63 --pattern $pat --mt 2 --nt 2 --kt 64 || exit
done
# reference points: LoFi model limit (|SrcA| <= 31, |SrcB| <= 127) is probed in P3 through the split
