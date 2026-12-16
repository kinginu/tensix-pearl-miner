# miner: the host side, shared by Blackhole and Wormhole

`../mine.sh` is the one-command start. Underneath it is one entry point, `miner/pearl-miner {build|start|status|stop|offline}`, the same on both architectures. The architecture is detected from the PCI device id (`PEARL_ARCH=blackhole|wormhole` overrides it) and selects the device library and kernels in `blackhole/` or `wormhole/`. How it works: [docs/DESIGN.md](../docs/DESIGN.md).

## Layout

| path | role |
|---|---|
| `pearl-miner` | entry point (build, start, status, stop, offline driver) |
| `env.sh` | shared environment: architecture and chip detection, `TT_METAL_HOME`, tt-metal runtime variables, busy-board check |
| `config.example.json` | pool configuration template (`mine.sh` writes `config.local.mine.json` from it; a hand-written `config.local.json` is ignored by git, keep it mode 600) |
| `run_chip.sh` | one pool miner process on one chip (started by the supervisor) |
| `smoke_test.sh` | on-device check of a fresh build on one chip (selftest, golden mode, 2 min of offline mining) |
| `wallet_create.sh` | creates a wallet with the official `oyster` binary; secrets go only to mode-600 files |
| `py/miner.py` | offline driver: modes `selftest`, `golden`, `timing`, `mine` (synthetic headers, every share verified) |
| `py/pbcommon.py` | protocol parameters, nonce placement, seeds, per-architecture settings, ctypes bindings |
| `py/workers.py` | share verifier and completeness checker side processes (offline driver) |
| `py/pool_client.py` | the only network connection: Stratum client, local job/share socket, share gate, halts |
| `py/pool_miner.py` | one chip on the pool |
| `py/share_worker.py` | per-chip share check (official PlainProof + verifier + reference hash) before submission |
| `py/bshare.py` | B' generated once per pool header into `/dev/shm`, shared by the chips |
| `py/supervisor.py` | restarts, hang recovery (board reset), thermal stop, under-volting around each miner run, the dispatch fallback, the per-chip summary after each open |
| `py/startup.py` | Blackhole, run by `mine.sh` and `pearl-miner start` only: the one-time under-volting question, the per-chip choices of a start (a quick under-volting verification where needed), the summary block, missing-patch notices; writes `LOGDIR/startup.json` |
| `py/dispatch.py` | Blackhole dispatch type: `auto` (default) tries Ethernet dispatch and falls back to Tensix when tt-metal refuses it, remembered per tt-metal build in `logs/dispatch-auto.json` |
| `undervolt`, `py/undervolt.py` | Blackhole, experimental, asked once at the first start: per-chip core voltage below the firmware floor (`status`, `profile`, `apply`, `restore`, `calibrate`; exit codes in its `--help` header and in the Blackhole README); read "Under-volting" in [blackhole/README.md](../blackhole/README.md) before using it |
| `py/status.py`, `py/stage_summary.py`, `py/summarize.py` | status screen and log summaries |
| `bench/` | Blackhole multi-chip offline benchmark (`run_box.sh`) with telemetry, host monitor and thermal watchdog; kernel-version comparison on one chip (`kernel_ab.sh`); `bench/py/` summaries and the power model |
| `tests/` | host-side tests that need no device |

## Chip numbering

- **Blackhole**: chip N is `/dev/tenstorrent/N`; a P300 board is two PCIe devices, chips 2i and 2i+1.
- **Wormhole**: the unit is a board, numbered in PCI address order (the order tt-metal's `TT_VISIBLE_DEVICES` uses, which need not match `/dev/tenstorrent/N`); `PEARL_CHIPS`, `--chips`, `chipN/HOLD` and the status table count boards. Two processes cannot share an n300, so one process drives the board's L (PCIe) and R (Ethernet) chips as a 1 x 2 mesh (`PEARL_MESH=1x2`, 64 worker cores per chip with Ethernet dispatch, `PB_DISPATCH_ETH=1`). An n150 board opens as a single chip (untested).

On Blackhole the supervisor treats chips 2i and 2i+1 as one board for holders, hangs and resets. On Wormhole it stops every board after a hang and then resets all of them, because a single-board reset on a four-board host left that board unable to open (Ethernet heartbeat timeout).

## Build

```
export TT_METAL_HOME=/path/to/tt-metal          # a built tree; see Requirements in the main README
miner/pearl-miner build                          # -> blackhole/build/libpbminer.so or wormhole/build/libpbminer.so
```

The kernels are compiled by tt-metal at run time (JIT) from `blackhole/kernels/` or `wormhole/kernels/`, into `.jitcache/` in the repository. The Wormhole library also reads firmware telemetry through tt-metal's internal UMD headers, so it is built against the tt-metal source tree in `TT_METAL_HOME`.

## Run on a pool by hand

```
cp miner/config.example.json miner/config.local.json && chmod 600 miner/config.local.json   # set wallet (and host)
miner/pearl-miner start --check-every 2000    # tmux session "pearl-miner"; args go to every chip's miner
miner/pearl-miner status
miner/pearl-miner stop                        # miners drain and close their chips; waits up to 15 min
```

Environment (all optional except `TT_METAL_HOME`):

| variable | default | meaning |
|---|---|---|
| `PEARL_ARCH` | detected | `blackhole` or `wormhole` |
| `PEARL_POOL_CONFIG` | `miner/config.local.json` | pool configuration |
| `PEARL_CHIPS` | every chip found | chips to mine on, e.g. `"0 1"` |
| `PEARL_LOGDIR` | `logs/pool` | logs, status files, `HALT` / `THERMAL_HALT` markers |
| `PEARL_PY` | `.venv/bin/python` | Python with numpy, blake3 and the official `pearl_mining` binding |
| `PEARL_ALLOWED_HOLDERS` | empty | comma-separated command-line substrings of processes that may hold the chips besides the miners (e.g. a read-only power logger) |
| `PEARL_TT_SMI` | `tt-smi` | tt-smi used for board resets after a hang |
| `PEARL_PSPLIT` | equal | Wormhole: panels per chip of each board's mesh, `"BOARD=L,R ..."`, e.g. `"0=30,34"`; L + R must equal 2 x `--panels` (64 by default). an uneven split gave 54.50 instead of 52.88 TH/s on one board with the release kernel; the best split differs per board. Use even shares: an odd share turns PB_W6 off (a warning says so) |
| `PEARL_JIT_CACHE` | `.jitcache` | per-chip JIT cache root |
| `PEARL_UNDERVOLT` | unset: asked once | Blackhole: `auto` (each chip's profile; a chip without one is verified at 685 mV once), `profile` (profiles only), a set value 670-700, or `off`. Unset: the decision on record, else the question at a terminal, else off |
| `PEARL_ACCEPT_UNDERVOLT_RISK` | unset | Blackhole: `1` enables under-volting without the question (mode `auto` unless `PEARL_UNDERVOLT` says otherwise), for unattended machines; nothing is recorded |
| `PEARL_UNDERVOLT_ASK` | unset | Blackhole: `1` asks the question again |
| `PB_DISPATCH_ETH` | `auto` | Blackhole: `auto`, `1` (insist on Ethernet dispatch) or `0` (Tensix dispatch); Wormhole: `1`, set by `env.sh` |

An unattended machine (no terminal, for example started from a service or a script) gets no question: with nothing set it mines at the firmware's defaults and says so in one line. `PEARL_UNDERVOLT=profile` or a set value without the acknowledgement or a recorded yes also mines at the defaults, with that reason in the summary.

Pool configuration fields: `host`, `port`, `tls`, `wallet` (your payout address), `worker`, `agent`, `proof_field` (`plain_proof`), `jsonrpc` (`true` for pools that require `"jsonrpc":"2.0"`). The client speaks the plain-proof Stratum dialect of HeroMiners ([PROTOCOL.md](../docs/PROTOCOL.md) section 19).

`HALT` (pool client: certificate version change, invalid share, repeated rejects) and `THERMAL_HALT` in the log directory block a restart until a person removes them.

Job switches and operation:

- Each miner long-polls the pool client, starts B' for a new header as soon as it arrives, and checks the job again right before it queues a pass: 0.74 s from notify to the new job's passes queued (1.50 s without the long poll).
- `--policy-file FILE` (miner and pool client, re-read while running) can keep mining a job after a same-height refresh and still submit its shares: `{"keep_same_height_s": 33, "prev_max_age": 2, "prev_grace_s": 40, "prev_max_per_hour": 30}`. The pool client never sends a share for a previous block height. Off by default. HeroMiners counted all 54 test shares up to 3 refreshes (75 s) old as good and credited them; following every second refresh (`keep_same_height_s` 40, `prev_max_age` 2) gained 1.35 % per chip.
- `LOGDIR/chipN/HOLD` drains and closes chip N and keeps it stopped until the file is removed.
- `PEARL_SUP_ARGS="--pool2-config CFG --pool2-chips N ..."` runs a second pool session with its own worker name for the listed chips (commas may separate the words of `--pool2-args`, `--pool2-miner-args` and `--pool-args`).
- `--double-b` keeps two B' buffers so the next B' can upload while the old passes drain (Blackhole only). B' generation, not the upload, ends later than the drain, so it does not shorten switches and is off by default.

## Running on several machines

- **One wallet, one worker name per machine.** Every machine pays to the same address; give each a distinct worker name (`./mine.sh ADDRESS --worker NAME`, or `worker` in the pool configuration) so the pool reports the machines separately.
- **One supervisor per machine.** Start the miner once per machine (`./mine.sh` or `miner/pearl-miner start`); never two supervisors on one host.
- **An environment file per machine.** Keep `TT_METAL_HOME`, `PEARL_*` and any `PEARL_ALLOWED_HOLDERS` in a file (for example `pearl.env`) and `source` it before every `mine.sh` or `pearl-miner` command; `pearl-miner start` passes the `TT_*` and `PEARL_*` variables into its tmux session even when a tmux server is already running.
- **Manual reset of one Blackhole board** with tt-smi 3.x: stop or hold both chips of the pair first, then `tt-smi -r 2,3 --no_reinit` (the two `/dev/tenstorrent` indices of the P300). On Wormhole reset all boards (`tt-smi -r`).
- **Bring up one machine at a time.** A loaded QuietBox draws over 1 kW at the board inputs; start the next machine only after the previous one runs steadily, and check that the circuit carries the combined load.

## Offline driver

```
miner/pearl-miner offline 0 --mode selftest                       # bfp8 encoder vs tt-metal's packer
miner/pearl-miner offline 0 --mode golden --m 256 --panels 4      # every hash tile vs the reference model
miner/pearl-miner offline 0 --mode timing --m 16384 --panels 32 --passes 14
TMO=1500 miner/pearl-miner offline 0 --mode mine --tag mine --minutes 12 --check-every 25 --nominal-tmacs 95
.venv/bin/python miner/py/summarize.py logs/offline
```

Kernel-version comparison (the reference metric of docs/RESULTS.md section 8), one chip at a time with the rest of the machine idle: `miner/bench/kernel_ab.sh CHIP OUT 8 v010:PB_KERNEL=0.1.0 v020` for each chip (swap the order on every other chip), then `.venv/bin/python miner/bench/py/kernel_ab_summary.py OUT_PARENT v010 v020` over the directories `OUT_PARENT/chipN`. On Wormhole set `PEARL_N300_CHIP=L` or `R` to load one chip of a board.

Multi-chip offline benchmark on Blackhole (four loaded chips draw over 1 kW at the board inputs, so it needs an explicit opt-in): `ALLOW_MULTI_CHIP=1 miner/bench/run_box.sh TAG 16 20 0 1 2 3 -- --check-every 100 --check-threads 2 --nominal-tmacs 95 --b-threads 4`, then `.venv/bin/python miner/bench/py/box_summary.py logs/bench/TAG`. Board input power appears in the summary only if a board power log (`ttpower-YYYYMMDD.csv`, columns `timestamp_utc`, one column per board in W, total W) is found in `PEARL_BOARD_POWER_DIR`.

Power-test knobs (any non-default value gives wrong hashes; never use them for mining): `PB_FIDELITY`, `PB_KREP`. `PB_GRID_NX`, `PB_GRID_NY` (a smaller grid: the first columns and rows) kept the hashes exact on every Blackhole grid tested (not re-tested on Wormhole); the host side takes the core count from the opened device.

Grid and start options (Blackhole, [blackhole/README.md](../blackhole/README.md)): the dispatch type is `auto` by default (`PB_DISPATCH_ETH` unset or `auto`): `run_chip.sh` and `pearl-miner offline` ask tt-metal for Ethernet dispatch, and if tt-metal refuses it (stock tt-metal does; the patch is in [patches/README.md](../patches/README.md), with which a P300c chip runs 120 workers) the miner exits with code 7 and the chip is opened again in a new process with Tensix dispatch, once; `--dispatch-eth` (`PB_DISPATCH_ETH=1`) insists on Ethernet dispatch (a refusal is a configuration error), `--no-dispatch-eth` (`PB_DISPATCH_ETH=0`) uses Tensix dispatch. On Wormhole Ethernet dispatch is the scripts' default, as before. The JIT cache directory of a Blackhole chip has the suffix `-eth` when it is opened with Ethernet dispatch. `--ramp-ms MS` (`PB_RAMP_MS`, experimental, Blackhole only) staggers the start of the grid rows for MS milliseconds. Both are accepted by `miner.py`, `pool_miner.py` and `./mine.sh`. `pearl-miner start` passes the documented device switches (the list in `miner/pearl-miner`) to the miners and prints them.

Miner exit codes: 0 normal end, 3 pool client halted, 5 the device refused a pass, 6 configuration error (the supervisor disables the chip and shows the message), 7 Blackhole with dispatch `auto`: tt-metal refused Ethernet dispatch (the supervisor starts the chip again with Tensix dispatch and uses Tensix for every chip for the rest of the run), 124 device hang (reset the board before the next open). Without `--nominal-tmacs`, the offline share bound uses `--nominal-tmacs-core` (or 1.249 T MAC/s per core on Blackhole) times the device's core count.

## Tests without a device

```
.venv/bin/python -m pytest -q miner/tests                          # imports, target encoding, nonce layout, architecture selection,
                                                                   # under-volting guard rails and supervisor policy (fake driver)
clang++-20 -O3 -march=native -std=c++20 -fPIC -shared -o common/build_gen/libpbgen.so common/gen.cpp
.venv/bin/python miner/py/test_gen.py common/build_gen/libpbgen.so   # host generator vs reference model
PEARL_SYSFS=/path/to/fake/sysfs ./mine.sh prl1p... --dry-run       # detection and commands on a simulated host
```
