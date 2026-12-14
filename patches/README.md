# patches: changes to tt-metal that some miner options need

These patches are not part of upstream tt-metal. Apply them only for the option that needs them.

## tt-metal-blackhole-eth-dispatch.patch

Needed for `--dispatch-eth` / `PB_DISPATCH_ETH=1` on Blackhole. With it, tt-metal runs dispatch on Ethernet cores, so the Tensix column it otherwise keeps for dispatch becomes a worker column: 12 x 10 = 120 workers on a P300c chip instead of 11 x 10 = 110.

Stock tt-metal cannot open a Blackhole chip with Ethernet dispatch, for two independent reasons:

1. The Ethernet-dispatch core descriptor (`tt_metal/core_descriptors/blackhole_140_arch_eth_dispatch.yaml`) lists logical Ethernet cores 0..13, but a Blackhole chip with Ethernet has 12 (the firmware always turns two off), and tt-metal passes the two missing entries on. The open fails before any firmware is loaded with `No core coordinate found at location: (0, 12, ETH, LOGICAL)`.
2. Behind that, the link budget for kernels on idle Ethernet cores (24 KiB, shared with the firmware text) is too small for the dispatch kernels, which then fail to link (`idle_erisc.elf ... overflows region`).

The patch skips descriptor entries the chip does not have, and gives idle-Ethernet-core kernels the firmware size plus the kernel-config ring as link budget (the kernel is relocated into that ring at launch). It also adds a host-side gtest, `EthDispatchCores.EthDispatchCoresExistOnTheChip`, in `unit_tests_dispatch`. Both failures were still present on upstream main of 2026-12-14; tt-metal's Blackhole CI does not run Ethernet dispatch.

Made against upstream tt-metal `b0eb80aa` (with one unrelated ttnn kernel fix that the patch does not touch). Tested on one P300c chip, firmware 19.15.0.0: the miner in golden mode at 120 workers and offline mining ([results/grids/blackhole.txt](../results/grids/blackhole.txt), section 6). Other boards and other tt-metal revisions were not tested; on a newer tree the patch may need to be re-applied by hand.

Apply and rebuild:

```
cd $TT_METAL_HOME
git apply --check /path/to/tensix-pearl-miner/patches/tt-metal-blackhole-eth-dispatch.patch
git apply /path/to/tensix-pearl-miner/patches/tt-metal-blackhole-eth-dispatch.patch
./build_metal.sh                     # or the build command you used for this tree
cd /path/to/tensix-pearl-miner
rm -rf .jitcache                     # kernels and firmware are rebuilt with the new memory map
miner/pearl-miner build
miner/pearl-miner offline 0 --mode golden --m 256 --panels 4 --dispatch-eth
```

The `layout:` line printed at start must say `12 x 10 = 120 workers ... Ethernet dispatch` (on a P300c chip), and golden mode must report `"ok": true` for every nonce. Then mine with `./mine.sh ADDRESS --dispatch-eth`. Without the patch the miner stops at open with tt-metal's message and exit code 6 (configuration error).
