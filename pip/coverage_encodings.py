"""Port of unpredictability.rs noise_coverage_row_parameters: strip codes, classes and coefficient ranges per (lg2_delta, g).

Usage: python coverage_encodings.py  -> calibration/coverage_encodings.txt
"""
import os

from tensix_policy import g

HERE = os.path.dirname(os.path.abspath(__file__))


def row_parameters(lg2_delta, gs, norm, encoding):
    base = 2 * (127 + 7) + 2 + lg2_delta
    assert 32768 <= norm < 65536 and base <= encoding < base + 6
    signal = g.rational_to(g.to_f32, g.Fraction(norm) * g.Fraction(2) ** (encoding - 283 - lg2_delta))
    factor = g.f32_of_decimal(gs[1] if encoding == base else gs[0])
    t = g.e4m3_from_f32(g.f32_mul(factor, signal))
    cls = t - 0x2C if (encoding == 269 and t <= 0x33) else 0
    coef = 8192 if encoding == 269 else (((43008 * ((8 + (t & 7)) << ((t >> 3) - 5))) << (283 - encoding)) // (32 * norm))
    return t, coef, 1 + cls


def main():
    lines = ["check-4 row parameters over every normalised sigma (norm in [2^15, 2^16), 6 slots); class 0 = uncapped",
             "the AIR hard-codes the small-noise slot at encoding 269 with cap classes for strip codes 0x2c..0x33"]
    for lg2, gs in ((0, ("0.105", "0.105")), (0, ("0.12", "0.12")), (0, ("0.15", "0.15")), (0, ("0.08", "0.08")),
                    (1, ("0.2", "0.2")), (1, ("0.21", "0.21")), (-1, ("0.08", "0.1"))):
        base = 270 + lg2
        codes, coefs, classes = set(), [], set()
        for norm in range(32768, 65536, 7):
            for enc in range(base, base + 6):
                t, c, r = row_parameters(lg2, gs, norm, enc)
                codes.add(t)
                classes.add(r)
                if enc != 269:
                    coefs.append(c)
        lines.append(f"lg2_delta={lg2:+d} g={gs}: base encoding {base}; uses slot 269: {base == 269}; strip codes "
                     f"{min(codes):#04x}..{max(codes):#04x}; LOG16 regions used {sorted(classes)}; large-noise coefficient "
                     f"range {min(coefs)}..{max(coefs)}")
    out = "\n".join(lines)
    open(os.path.join(HERE, "calibration", "coverage_encodings.txt"), "w").write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
