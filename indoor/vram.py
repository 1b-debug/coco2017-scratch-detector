"""Controlled Windows process-dedicated memory sample, outside timing runs."""
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
from indoor.bench import measure
from indoor.data import Indoor
from indoor.evaluate import setup
from indoor.pilot import configure


class Value(ct.Structure):
    _fields_ = [("status", ct.c_uint32), ("value", ct.c_int64)]


def check(status):
    if status:
        raise RuntimeError(hex(status & 0xffffffff))


class Memory:
    def __init__(self):
        self.lib = ct.WinDLL("pdh")
        self.query = ct.c_void_p()
        check(self.lib.PdhOpenQueryW(None, 0, ct.byref(self.query)))
        self.handles = {}
        listing = subprocess.check_output(["typeperf.exe", "-qx", "GPU Process Memory"])
        for line in listing.decode("ascii", errors="ignore").splitlines():
            if "(pid_"+str(os.getpid())+"_" in line and line.endswith("\\Dedicated Usage"):
                handle = ct.c_void_p()
                check(self.lib.PdhAddEnglishCounterW(self.query, ct.c_wchar_p(line), 0, ct.byref(handle)))
                self.handles[line] = handle
        if not self.handles:
            raise RuntimeError("no observable process counter")

    def read(self):
        check(self.lib.PdhCollectQueryData(self.query))
        values = []
        for handle in self.handles.values():
            out = Value()
            check(self.lib.PdhGetFormattedCounterValue(handle, 0x400 | 0x1000, None, ct.byref(out)))
            if out.status > 1:
                raise RuntimeError(out.status)
            values.append(out.value)
        return values


def run(root, graphs, model, mode, bits, dest):
    configure()
    data = Indoor(root)
    runner = setup(root, model, int(bits), mode, graphs, None)
    ids = data.subset("dev")
    for i in ids[:10]:
        measure(data.image(i), runner)
    torch.cuda.synchronize()
    memory = Memory()
    samples = []
    for i in ids[:100]:
        measure(data.image(i), runner)
        torch.cuda.synchronize()
        samples.append([time.perf_counter_ns(), memory.read()])
    check(memory.lib.PdhCloseQuery(memory.query))
    peak = max(sum(r[1]) for r in samples)
    if peak <= 0:
        raise RuntimeError("no dedicated memory reported")
    dest.mkdir()
    (dest/"counter.json").write_text(json.dumps(dict(counters=list(memory.handles), samples=samples, peak=peak)))
    print(model, mode, bits, peak, len(samples))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:6], Path(sys.argv[6]))
