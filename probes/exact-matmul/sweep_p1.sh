#!/bin/bash
# P1: exactness of bf16 / bfp8 inputs, fp32 DST, HiFi2, over shapes, K and data patterns; plus must-fail controls.
DIR=$(cd "$(dirname "$0")" && pwd); mkdir -p $DIR/logs; L=$DIR/logs/p1.log; : > $L
for fmt in bf16 bfp8; do
  for pat in rand max mixed alt small; do
    for mt in 1 2 4; do
      for kt in 1 4 32 64 128; do
        kb=4; [ $kt -lt 4 ] && kb=1
        $DIR/one.sh P1 $L --fmt $fmt --fid 2 --pattern $pat --range 63 --mt $mt --nt $mt --kt $kt --kb $kb --seed $kt || exit
      done
    done
  done
done
# controls (must fail)
for kt in 4 64 128; do
  for fid in 2 4; do $DIR/one.sh CTRL127 $L --fmt bf16 --fid $fid --range 127 --mt 2 --nt 2 --kt $kt || exit; done
  $DIR/one.sh CTRL127bfp8 $L --fmt bfp8 --fid 2 --range 127 --mt 2 --nt 2 --kt $kt || exit
  $DIR/one.sh CTRL_LOFI63 $L --fmt bf16 --fid 1 --range 63 --mt 2 --nt 2 --kt $kt || exit
  $DIR/one.sh CTRL_PERTURB $L --fmt bf16 --fid 2 --range 63 --mt 2 --nt 2 --kt $kt --perturb || exit
  $DIR/one.sh CTRL_PERTURB $L --fmt bfp8 --fid 2 --range 63 --mt 2 --nt 2 --kt $kt --perturb || exit
done
for pat in max mixed alt small; do
  $DIR/one.sh CTRL127 $L --fmt bf16 --fid 2 --range 127 --pattern $pat --mt 2 --nt 2 --kt 64 || exit
  $DIR/one.sh CTRL_LOFI63 $L --fmt bf16 --fid 1 --range 63 --pattern $pat --mt 2 --nt 2 --kt 64 || exit
done
# reference points: LoFi model limit (|SrcA| <= 31, |SrcB| <= 127) is probed in P3 through the split
