# golden: CPU reference model of the Pearl V3 proof of work

- `pearl_golden.py`: an independent implementation of every step of the V3 (salted noise-seed) NoisyGEMM proof of work in Python (numpy + `blake3`): job key, commitments, salt, seeds, noise, jackpot, hash and target. It is the reference for every device check in this repository. [docs/PROTOCOL.md](../docs/PROTOCOL.md) maps each step to the upstream source.
- `official_bridge.py`: builds official `PlainProof`s for golden tiles (tests only).
- `test_golden_vs_official.py`: 57 tests against the official `pearl_mining` binding, including that golden hits pass the official verifier, the degenerate operands this miner uses (A = B = 0 plus a nonce in the tail), and the legal tile shapes.

Run (from the repository root, after the setup in the main README):

```
.venv/bin/python -m pytest -q golden
```

Measured: 57 passed (about 100 s on 4 cores).
