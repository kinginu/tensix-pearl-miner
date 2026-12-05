# common: code shared by the Blackhole and Wormhole device sides

| file | role |
|---|---|
| `gen.cpp` | host hot path: noise PRNG, `E_A` / `E_B`, bfp8 encoding into the device tile layouts (compiled into both device libraries) |
| `blake3_1block.h` | one keyed BLAKE3 compression, for the data-movement RISCs and the host |
| `hashing.h` | per hash tile readout, hash, target compare and hit records (both architectures' reader and writer kernels) |
