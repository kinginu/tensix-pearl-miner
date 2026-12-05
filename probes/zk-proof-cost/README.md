# zk-proof-cost: ZK certificate cost for the miner's share shape

`proof_bench.py` times `generate_proof_v3` (official binding) for one share of the miner's shape (m 16384, n 337,920, k 4160, r 128, 16 x 16 tile). The official `pearl-gateway` pool mode would need one such certificate per share; public pools take plain proofs instead (about 50 ms to build).

| threads | proof time | CPU | peak RSS | certificate size |
|---|---|---|---|---|
| 16 | 5.5-6.9 s | 84-97 core-s | 6.0 GB | 59,724 B |
| 4 | 10.4-12.2 s | 41-46 core-s | 5.7 GB | 59,724 B |

No device needed: `../../.venv/bin/python proof_bench.py --help`.
