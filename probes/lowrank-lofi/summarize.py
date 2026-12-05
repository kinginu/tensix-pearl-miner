"""Prints the model-evaluation table from eval lines: summarize.py LOG."""
import json, sys
rows = [json.loads(l[5:]) for l in open(sys.argv[1]) if l.startswith("eval,")]
print(f"{'scheme':18s} {'seed':>4s} {'exact':>5s} {'mismatch/elements':>20s} {'L mean/max':>11s} {'issues mean/max':>15s} {'bad lanes':>9s} {'expl':>6s} {'by E':>14s} {'SrcA wide':>9s} {'SrcB wide':>9s} {'bfp8 bad':>8s}")
for r in sorted(rows, key=lambda r: (r['scheme'], r['seed'])):
    print(f"{r['scheme']:18s} {r['seed']:4d} {'yes' if r['exact'] else 'NO':>5s} {r['mismatches']:>10d}/{r['elements']:<9d} {r['L_mean']:6.1f}/{r['L_max']:<4d} {r['issues_mean']:8.1f}/{r['issues_max']:<6d} {r['bad_lanes']:9d} {r['bad_lanes_with_m32_x_ge64']:6d} {json.dumps(r['bad_lanes_by_E']):>14s} {r['srca_operands_too_wide']:9d} {r['srcb_operands_too_wide']:9d} {r['bfp8_unrepresentable']:8d}")
