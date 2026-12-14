# patches: optional changes to tt-metal

None of these patches is part of upstream tt-metal, and none is needed: the miner runs on stock tt-metal without them (110 workers on a P300c, Tensix dispatch). Nothing in this repository applies them; apply them by hand to your tt-metal tree and rebuild. Together, on a P300c with 120 workers and Ethernet dispatch, they made the miner 3.7 % faster at the same power than the defaults on stock tt-metal (mean over 4 chips, [results/patches/blackhole.txt](../results/patches/blackhole.txt)).

| file | needed for | effect, mean over 4 P300c chips | apply in |
|---|---|---|---|
| `tt-metal-blackhole-eth-dispatch.patch` | `--dispatch-eth` / `PB_DISPATCH_ETH=1` | 120 workers instead of 110 | the tt-metal tree |
| `tt-metal-blackhole-dest-clock-gating.patch` | nothing (always active once applied) | +1.8 % at 110 workers, +1.9 % at 120 | the tt-metal tree |
| `tt-umd-blackhole-no-l2cpu-busy-flag.patch` | nothing (always active once applied) | +0.4 % | tt-metal's UMD submodule |

## tt-metal-blackhole-eth-dispatch.patch

Needed for `--dispatch-eth` / `PB_DISPATCH_ETH=1` on Blackhole. With it, tt-metal runs dispatch on Ethernet cores, so the Tensix column it otherwise keeps for dispatch becomes a worker column: 12 x 10 = 120 workers on a P300c chip instead of 11 x 10 = 110.

Stock tt-metal cannot open a Blackhole chip with Ethernet dispatch, for two independent reasons:

1. The Ethernet-dispatch core descriptor (`tt_metal/core_descriptors/blackhole_140_arch_eth_dispatch.yaml`) lists logical Ethernet cores 0..13, but a Blackhole chip with Ethernet has 12 (the firmware always turns two off), and tt-metal passes the two missing entries on. The open fails before any firmware is loaded with `No core coordinate found at location: (0, 12, ETH, LOGICAL)`.
2. Behind that, the link budget for kernels on idle Ethernet cores (24 KiB, shared with the firmware text) is too small for the dispatch kernels, which then fail to link (`idle_erisc.elf ... overflows region`).

The patch skips descriptor entries the chip does not have, and gives idle-Ethernet-core kernels the firmware size plus the kernel-config ring as link budget (the kernel is relocated into that ring at launch). It also adds a host-side gtest, `EthDispatchCores.EthDispatchCoresExistOnTheChip`, in `unit_tests_dispatch`. Both failures were still present on upstream main of 2026-12-14; tt-metal's Blackhole CI does not run Ethernet dispatch.

Made against upstream tt-metal `b0eb80aa` (with one unrelated ttnn kernel fix that the patch does not touch); it also applies unchanged to upstream `4c605266`. Tested on P300c chips, firmware 19.15.0.0: golden mode at 120 workers and offline mining on both revisions ([results/grids/blackhole.txt](../results/grids/blackhole.txt), section 6; [results/patches/blackhole.txt](../results/patches/blackhole.txt)). On 4 chips, 120 workers mined 1.2 % faster than 110 on average (+0.9 to +2.0 %): at 120 workers the chips run close to the firmware's 800 MHz clock floor, so the extra cores only partly turn into rate.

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

## tt-metal-blackhole-dest-clock-gating.patch

tt-metal's BRISC firmware writes `RISCV_DEBUG_REG_DEST_CG_CTRL = 0` on Blackhole at device setup, which turns off the clock gaters of the Dst register file; the hardware enables them from reset (`0xFFFF_FF01`). The patch writes the reset value instead (one line in `tt_metal/hw/firmware/src/tt-1xx/brisc.cc`). The original write carries no stated reason; the only Dst gating caveat in the Blackhole ISA documentation concerns `MOVA2D` / `MOVB2D` with fp32 off, which the miner does not use.

Effect: the chip draws about 1.3-1.4 W less per 33 busy cores at a fixed clock (a plain tt-metal matmul loop, outputs byte-identical, time per launch unchanged), and at the 125 W limit the clock rises by 13-17 MHz: **+1.8 % at 110 workers and +1.9 % at 120 workers** (mean over 4 chips, cycles per pass unchanged). Golden-exact with both kernels, with Tensix and Ethernet dispatch, and in a 30-minute run at 120 workers.

Made against upstream tt-metal `b0eb80aa`; it also applies to upstream `4c605266` (offset only). Tested on both.

**tt-metal prefers precompiled firmware**: a built tree contains `tt_metal/pre-compiled/`, and at device open tt-metal takes the firmware from there whenever the directory for the configuration exists, without rebuilding it from the patched source. After applying the patch, regenerate it:

```
cd $TT_METAL_HOME
git apply /path/to/tensix-pearl-miner/patches/tt-metal-blackhole-dest-clock-gating.patch
mv tt_metal/pre-compiled tt_metal/pre-compiled.old    # keep the old firmware until the new one runs
TT_METAL_HOME=$PWD ./build_Release/tools/precompile_fw
cd /path/to/tensix-pearl-miner
miner/pearl-miner offline 0 --mode golden --m 256 --panels 4
```

(`./build_metal.sh` also runs `precompile_fw`, but only when its build step is out of date.) To test without regenerating, run with `TT_METAL_DISABLE_PRECOMPILED_FW=1`, which builds the firmware from source into the JIT cache.

## tt-umd-blackhole-no-l2cpu-busy-flag.patch

When tt-metal opens a Blackhole chip, its UMD asks the driver for the busy power state, which includes `L2CPU_ENABLE` (the clocks of the chip's X280 CPU clusters). The miner does not use them. The patch leaves L2CPU out of the busy flags (`BUSY_POWER_FLAGS` in `tt-umd/src/pcie/power_state.hpp`); the chip then runs with the L2CPU clocks stopped (firmware telemetry: 0 MHz instead of 800 MHz).

Effect: -0.8 W at 1350 MHz with the chip idle, **+0.35 % and +0.49 %** at the 125 W limit (two chips, both orders, equal temperature). Golden-exact.

It applies to the UMD of upstream tt-metal `4c605266` (UMD `16c7199c`) and newer, from the UMD directory:

```
cd $TT_METAL_HOME/tt_metal/third_party/umd
git apply /path/to/tensix-pearl-miner/patches/tt-umd-blackhole-no-l2cpu-busy-flag.patch
cd $TT_METAL_HOME && ./build_metal.sh
```

It does not apply to, and would have no effect on, older trees such as `b0eb80aa`: their UMD opens the device without power awareness, which the driver treats as a request for every power flag. The driver keeps the OR of the flags of every open file descriptor, so L2CPU stays on whenever any other process holds the chip open the same way (an older `tt-smi` or telemetry tool, for example); check with `grep flags /proc/<pid>/fdinfo/<fd>` (the `02000` bit is set for power-aware opens).
