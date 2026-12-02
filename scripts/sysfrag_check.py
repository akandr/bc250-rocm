#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (c) 2026 VoodooMods LLC
# Assisted-by: Claude (Anthropic)
"""Does each host-to-device copy arrive intact? One process, a few seconds; exit 1 if any batch arrived wrong.

The loop is the one that found the defect (logs/sysfrag-2026-11-26/): an inference-style loop that builds a fresh
float32 host array per batch (up to 1024 x 1 x 64 x 100 = 26 MB, smaller at the end of each source) and copies it
with torch.tensor(b, device="cuda"). HIP pins pageable copies of about 1 MiB and up through an SVM registration, so
every batch maps and unmaps host pages, and glibc moves heap pages between batches. After each copy an exact
checksum of the batch as it sits on the GPU (int64 sum of the int32 view, computed by a GPU kernel) is compared with
the host array's. On a mismatch the GPU copy is read back: how many 4-byte words are wrong, in how many runs, and how
many equal one of the last 8 batches' words at the same offsets (stale data). The data is synthetic and seeded, so a
mismatch is never a property of the data; a small conv net with random weights runs on each batch so that GPU memory
is allocated and freed between copies as in real use (FORWARD=0 turns it off).

Env: PASSES (5), SOURCES (24), SEED (0), FORWARD (1). Needs PyTorch with a working GPU and numpy.
Prints one JSON line.
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn

PASSES = int(os.environ.get("PASSES", "5"))
SOURCES = int(os.environ.get("SOURCES", "24"))
SEED = int(os.environ.get("SEED", "0"))
FORWARD = os.environ.get("FORWARD", "1") == "1"
WIN, STEP, ROWS, MAXB = 100, 25, 64, 1024
dev = "cuda"

shape_rng = np.random.default_rng(0)      # shapes are fixed, so MIOpen tunes them once, not once per seed
rng = np.random.default_rng(SEED)        # values depend on SEED
# Sources shaped like the recordings that found the defect: 64 x 20k-32k float16, windows every 25 columns, a
# random subset of them kept (as a label filter would), so batch sizes vary from a few hundred windows to 1024.
sources = []
for _ in range(SOURCES):
    F = rng.standard_normal((ROWS, int(shape_rng.integers(20000, 32000)))).astype(np.float16)
    starts = np.arange(0, F.shape[1] - WIN + 1, STEP)
    sources.append({"F": F, "starts": starts[shape_rng.random(starts.size) < shape_rng.uniform(0.3, 1.0)]})

net = None
if FORWARD:
    torch.manual_seed(SEED)
    layers, c_in = [], 1
    for c in (16, 32, 64, 64):
        layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        c_in = c
    net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1)).to(dev).eval()


def build(si, i):
    s = sources[si]
    return (np.stack([s["F"][:, a:a + WIN] for a in s["starts"][i:i + MAXB]]).astype(np.float32) / 20.0)[:, None]


def gsum(t):
    return int(t.contiguous().view(-1).view(torch.int32).sum(dtype=torch.int64).item())


def hsum(a):
    return int(a.ravel().view(np.int32).sum(dtype=np.int64))


def describe(host, got, earlier):
    h, g = host.ravel().view(np.uint32), got.ravel().view(np.uint32)
    w = np.nonzero(h != g)[0]
    brk = np.nonzero(np.diff(w) != 1)[0]
    lens = np.concatenate([w[brk], [w[-1]]]) - np.concatenate([[w[0]], w[brk + 1]]) + 1
    d = {"wrong_words": int(w.size), "of": int(h.size), "runs": int(lens.size), "longest_run": int(lens.max()),
         "first_byte": int(w[0] * 4), "zeros": int((g[w] == 0).sum())}
    # Stale data: the wrong words that equal an earlier batch's words at the same offsets, for the best of the
    # last HISTORY batches (1 = the batch just before).
    d["equal_to_earlier_batch"], d["batches_back"] = 0, None
    for back, key in enumerate(reversed(earlier), 1):
        p = build(*key).ravel().view(np.uint32)
        ok = w[w < p.size]
        n = int((p[ok] == g[ok]).sum())
        if n > d["equal_to_earlier_batch"]:
            d["equal_to_earlier_batch"], d["batches_back"] = n, back
    return d


out = {"pid": os.getpid(), "seed": SEED, "passes": PASSES, "forward": FORWARD, "batches": 0, "bad": []}
t0 = time.time()
HISTORY = 8
recent = []                              # keys of the last HISTORY batches; rebuilt on demand, never kept alive
with torch.no_grad():
    for k in range(PASSES):
        bi = 0
        for si, s in enumerate(sources):
            for i in range(0, len(s["starts"]), MAXB):
                b = build(si, i)
                x = torch.tensor(b, device=dev)
                if gsum(x) != hsum(b):
                    got = x.cpu().numpy()
                    ev = {"pass": k, "batch": bi, "bytes": int(b.nbytes),
                          "readback_equals_host": bool(np.array_equal(got.view(np.uint32), b.view(np.uint32)))}
                    if not ev["readback_equals_host"]:
                        ev.update(describe(b, got, recent))
                    out["bad"].append(ev)
                if net is not None:
                    net(x).float().cpu()
                recent = (recent + [(si, i)])[-HISTORY:]
                bi += 1
                out["batches"] += 1
out["bad_batches"] = len(out["bad"])
out["seconds"] = round(time.time() - t0, 1)
out["ok"] = not out["bad"]
print(json.dumps(out), flush=True)
sys.exit(0 if out["ok"] else 1)
