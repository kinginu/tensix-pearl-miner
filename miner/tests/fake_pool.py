#!/usr/bin/env python3
"""A local stand-in for a pool, for testing the supervisor path without a network: it speaks the pool dialect of
py/pool_client.py on 127.0.0.1, sends a synthetic job every --job-seconds and accepts every share it is sent.

  .venv/bin/python miner/tests/fake_pool.py --port 14200 --tmacs 100
  pool configuration: {"host": "127.0.0.1", "port": 14200, "tls": false, "wallet": "test", "worker": "test"}

The share target gives about one share every --share-interval seconds at --tmacs. Shares are still built and verified
locally by the miner and the pool client; nothing leaves the host.
"""

import argparse
import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "py"))
import pbcommon as pc  # noqa: E402


def nbits_to_target(nb: int) -> int:
    e, mant = nb >> 24, nb & 0x7FFFFF
    return mant >> (8 * (3 - e)) if e <= 3 else mant << (8 * (e - 3))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=14200)
    ap.add_argument("--tmacs", type=float, default=100.0, help="expected T MAC/s of all miners together, for the share target")
    ap.add_argument("--share-interval", type=float, default=3.0)
    ap.add_argument("--job-seconds", type=float, default=190.0)
    ap.add_argument("--run-seed", type=int, default=1)
    a = ap.parse_args()
    target = nbits_to_target(pc.share_nbits(1.0 / a.share_interval, a.tmacs * 1e12))
    clients, state = set(), dict(job=0, accepted=0)

    def notify():
        h = pc.synthetic_header(a.run_seed, state["job"], int(time.time()))
        return dict(id=None, method="mining.notify", params=dict(job_id=f"{state['job']:08x}", header=h.hex(), target=f"{target:064x}",
                                                                  height=state["job"], cert_version=3))

    async def send(w, obj):
        w.write(json.dumps(obj).encode() + b"\n")
        await w.drain()

    async def handle(r, w):
        clients.add(w)
        try:
            while True:
                line = await r.readline()
                if not line:
                    break
                msg = json.loads(line)
                await send(w, dict(id=msg.get("id"), result=True, error=None))
                if msg.get("method") == "mining.authorize":
                    await send(w, notify())
                elif msg.get("method") == "mining.submit":
                    state["accepted"] += 1
        except (ConnectionError, ValueError):
            pass
        finally:
            clients.discard(w)
            w.close()

    srv = await asyncio.start_server(handle, "127.0.0.1", a.port, limit=1 << 22)
    print(f"fake pool on 127.0.0.1:{a.port}, target {target:064x}", flush=True)
    async with srv:
        while True:
            await asyncio.sleep(a.job_seconds)
            state["job"] += 1
            print(f"{time.strftime('%H:%M:%S', time.gmtime())} job {state['job']}, shares accepted so far {state['accepted']}", flush=True)
            for w in list(clients):
                try:
                    await send(w, notify())
                except ConnectionError:
                    clients.discard(w)


if __name__ == "__main__":
    asyncio.run(main())
