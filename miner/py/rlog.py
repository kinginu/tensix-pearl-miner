"""Append-only log files rotated by UTC date and fsynced at most every few seconds."""

from __future__ import annotations

import json
import os
import time


class DailyLog:
    """Writes lines to DIR/NAME-YYYYMMDD.EXT; switches file at UTC midnight; fsyncs every `sync_s` seconds."""

    def __init__(self, d: str, name: str, ext: str = "jsonl", sync_s: float = 5.0):
        self.d, self.name, self.ext, self.sync_s = d, name, ext, sync_s
        os.makedirs(d, exist_ok=True)
        self.day, self.f, self.t_sync = None, None, 0.0

    def _file(self):
        day = time.strftime("%Y%m%d", time.gmtime())
        if day != self.day:
            if self.f:
                self.f.flush()
                os.fsync(self.f.fileno())
                self.f.close()
            self.f = open(os.path.join(self.d, f"{self.name}-{day}.{self.ext}"), "a", buffering=1)
            self.day = day
        return self.f

    def line(self, s: str):
        f = self._file()
        f.write(s.rstrip("\n") + "\n")
        now = time.time()
        if now - self.t_sync >= self.sync_s:
            f.flush()
            os.fsync(f.fileno())
            self.t_sync = now

    def rec(self, obj: dict):
        obj.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + f".{int(time.time() * 1000) % 1000:03d}Z")
        self.line(json.dumps(obj, separators=(",", ":")))

    def sync(self):
        if self.f:
            self.f.flush()
            os.fsync(self.f.fileno())
            self.t_sync = time.time()


def write_atomic(path: str, obj: dict):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)
