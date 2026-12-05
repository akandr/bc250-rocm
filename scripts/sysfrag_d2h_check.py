#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Assisted-by: Claude (Anthropic)
"""Do device-to-host copies land where they should? One process, a few seconds; exit 1 if anything is wrong.

The host-to-device loop of scripts/sysfrag_check.py (a fresh float32 host array per batch, up to 26 MB, copied with
torch.tensor(b, device="cuda"), a small conv net between copies), plus, per batch:
  * a device-to-host copy of a SIGNATURE tensor the size of the batch into a fresh pageable host array. Every int64
    word of it is (0xD2 << 56) | (copy id << 32) | word index, computed on the GPU, so a word found anywhere names
    the copy and the offset it was written for;
  * a rolling pool of CANARY arrays (CANARY_MB in all, 1-8 MB each, int64 words (0xCA << 56) | (canary id << 32) |
    index). After each batch the four oldest canaries are freed and new ones allocated at once, so they take recently
    freed frames: the frames earlier copies wrote to. Every canary is checked after every device-to-host copy, and
    repaired after a hit so one hit is counted once.
Reported: destination words that did not arrive (and what is there instead: zeros, a signature, a canary word, other
data; for signatures, which copy and whether at the same offset within a 4 KiB page, from the virtual addresses of
the arrays, as a page-granular misdirection would leave them), and canary words that changed (and whether they now
hold a signature, and at which in-page offset). A GPU write landing in memory it was not aimed at shows as a changed
canary holding a signature; only this process's memory is watched.
Events also go to stderr as JSON lines as they happen (h2d_bad, d2h_bad, canary_hit), so a process that dies still
leaves them: a write landing in malloc's own bookkeeping kills the process before it prints its result.

PLANT=1 is a self-test of the detector, not of the board: at copy 5 it writes 8 words of copy 3's signature into a
canary and reports 2 zeroed destination words (marked "planted"), so the result must show one d2h_bad with
missing_words 2 and one canary_hit with signature_words 8, copies back [2] (their in-page offset is whatever the two
arrays' addresses give).

Env: PASSES (5), SOURCES (24), SEED (0), FORWARD (1), CANARY_MB (64), PLANT (0). Needs PyTorch with a working GPU and
numpy. Prints one JSON line; bad_batches counts batches with any wrong copy or canary hit, as in sysfrag_check.py.
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn

PASSES = int(os.environ.get("PASSES", "5"))
SOURCES = int(os.environ.get("SOURCES", "24"))
SEED = int(os.environ.get("SEED", "0"))
FORWARD = os.environ.get("FORWARD", "1") == "1"
CANARY_MB = int(os.environ.get("CANARY_MB", "64"))
PLANT = os.environ.get("PLANT") == "1"
WIN, STEP, ROWS, MAXB = 100, 25, 64, 1024
dev = "cuda"
SIG, CAN = np.int64(0xD2) << np.int64(56), np.int64(0xCA) << np.int64(56)
TOP = np.int64(0xFF) << np.int64(56)

shape_rng = np.random.default_rng(0)      # the same shapes as sysfrag_check.py
rng = np.random.default_rng(SEED)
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


def emit(kind, d):
    sys.stderr.write(json.dumps(dict(d, event=kind)) + "\n")
    sys.stderr.flush()


def decode(words):
    """Words holding a signature: (copy id, word index) arrays."""
    s = words[(words & TOP) == SIG]
    return ((s >> np.int64(32)) & np.int64(0xFFFFFF)).astype(np.int64), (s & np.int64(0xFFFFFFFF)).astype(np.int64)


canaries = {}                            # id -> array
next_cid = 0
dst_addr = {}                            # copy id -> virtual address of its destination, the last 64 copies


def page_offsets(ids, idx, base, at):
    """Of the signature words found at word positions `at` of an array at `base`: how many sit at the same offset
    within a 4 KiB page as where their copy wrote them, and how many name a copy too old to tell."""
    same = unknown = 0
    for v in np.unique(ids):
        m = ids == v
        a0 = dst_addr.get(int(v))
        if a0 is None:
            unknown += int(m.sum())
        else:
            same += int((((a0 + idx[m] * 8) % 4096) == ((base + at[m] * 8) % 4096)).sum())
    return same, unknown


def new_canary():
    global next_cid
    n = int(rng.integers(1 << 17, 1 << 20))          # 1-8 MB of int64
    a = np.empty(n, dtype=np.int64)
    a[:] = CAN | (np.int64(next_cid) << np.int64(32)) | np.arange(n, dtype=np.int64)
    canaries[next_cid] = a
    next_cid += 1


while sum(a.nbytes for a in canaries.values()) < CANARY_MB << 20:
    new_canary()

out = {"pid": os.getpid(), "seed": SEED, "passes": PASSES, "forward": FORWARD, "canary_mb": CANARY_MB,
       "plant": PLANT, "batches": 0, "h2d_bad": 0, "d2h_copies": 0, "d2h_bad": [], "canary_hits": []}
bad_batches = set()
t0 = time.time()
cid_copy = 0
with torch.no_grad():
    for k in range(PASSES):
        bi = 0
        for si, s in enumerate(sources):
            for i in range(0, len(s["starts"]), MAXB):
                b = build(si, i)
                x = torch.tensor(b, device=dev)
                if gsum(x) != hsum(b):
                    out["h2d_bad"] += 1; bad_batches.add(cid_copy)
                    emit("h2d_bad", {"pass": k, "batch": bi, "copy": cid_copy})
                if net is not None:
                    net(x).float().cpu()
                # device-to-host: a signature the size of the batch into a fresh pageable array
                n = b.nbytes // 8
                g = torch.arange(n, device=dev, dtype=torch.int64) + int(SIG | (np.int64(cid_copy) << np.int64(32)))
                dst = np.empty(n, dtype=np.int64)
                dst_addr[cid_copy] = dst.ctypes.data
                dst_addr.pop(cid_copy - 64, None)
                torch.from_numpy(dst).copy_(g)
                torch.cuda.synchronize()
                want = SIG | (np.int64(cid_copy) << np.int64(32)) | np.arange(n, dtype=np.int64)
                bad = np.nonzero(dst != want)[0]
                if bad.size:
                    got = dst[bad]
                    ids, idx = decode(got)
                    at = bad[(got & TOP) == SIG]             # where in dst the signature words were found
                    same, unknown = page_offsets(ids, idx, dst.ctypes.data, at)
                    pg = lambda i, b0=dst.ctypes.data: (b0 + i * 8) // 4096 - b0 // 4096
                    ev = {"pass": k, "batch": bi, "copy": cid_copy, "bytes": int(dst.nbytes),
                          # where dst starts within its page: 16 when glibc gave it a mapping of its own
                          "array_page_offset": int(dst.ctypes.data % 4096),
                          "missing_words": int(bad.size), "first_byte": int(bad[0] * 8),
                          "zeros": int((got == 0).sum()), "other_signature": int(ids.size),
                          "signature_copies_back": sorted({int(cid_copy - v) for v in ids})[:8],
                          "signature_same_offset": int((idx == at).sum()),
                          "signature_same_page_offset": same, "signature_offset_unknown": unknown,
                          # pages are 4 KiB virtual pages of dst (page 0 holds its first byte); shift = the page
                          # a word was found on minus the page its copy wrote it for
                          "signature_page_shift": sorted({int(v) for v in (pg(at) - pg(idx))})[:12],
                          "found_on_pages": int(np.unique(pg(at)).size),
                          "missing_pages": int(np.unique(pg(bad)).size),
                          "missing_page_starts": [int(v) for v in np.unique(pg(bad))[:12]],
                          "canary_words": int(((got & TOP) == CAN).sum())}
                    rest = got[((got & TOP) != SIG) & ((got & TOP) != CAN) & (got != 0)]
                    f32 = rest.view(np.float32)
                    ev["unaccounted_words"] = int(rest.size)
                    # the batches are float32 values well inside (-1, 1): old host-to-device data shows up here
                    ev["unaccounted_float32_in_batch_range"] = int((np.isfinite(f32) & (np.abs(f32) < 1.0)).sum())
                    ev["unaccounted_sample"] = [hex(int(v) & 0xFFFFFFFFFFFFFFFF) for v in rest[:6]]
                    out["d2h_bad"].append(ev); emit("d2h_bad", ev); bad_batches.add(cid_copy)
                if PLANT and cid_copy == 5:      # self-test: 8 words of copy 3 into a canary, 2 missing dest words
                    a0 = canaries[next(iter(canaries))]
                    a0[1000:1008] = SIG | (np.int64(3) << np.int64(32)) | np.arange(1000, 1008, dtype=np.int64)
                    saved = dst.copy(); dst[7:9] = 0
                    miss = np.nonzero(dst != want)[0]
                    ev = {"copy": cid_copy, "missing_words": int(miss.size), "zeros": int((dst[miss] == 0).sum()),
                          "planted": True}
                    out["d2h_bad"].append(ev); emit("d2h_bad", ev)
                    dst[:] = saved
                # every canary, after every device-to-host copy
                for c, a in canaries.items():
                    exp = CAN | (np.int64(c) << np.int64(32)) | np.arange(a.size, dtype=np.int64)
                    w = np.nonzero(a != exp)[0]
                    if w.size:
                        got = a[w]
                        ids, idx = decode(got)
                        at = w[(got & TOP) == SIG]
                        same, unknown = page_offsets(ids, idx, a.ctypes.data, at)
                        ev = {"pass": k, "batch": bi, "after_copy": cid_copy, "canary": c,
                              "array_page_offset": int(a.ctypes.data % 4096),
                              "changed_words": int(w.size), "first_byte": int(w[0] * 8),
                              "signature_words": int(ids.size),
                              "signature_copies_back": sorted({int(cid_copy - v) for v in ids})[:8],
                              "signature_same_page_offset": same, "signature_offset_unknown": unknown,
                              "pages": int(np.unique((a.ctypes.data + w * 8) // 4096).size), "zeros": int((got == 0).sum()),
                              "sample": [hex(int(v) & 0xFFFFFFFFFFFFFFFF) for v in got[:4]]}
                        out["canary_hits"].append(ev); emit("canary_hit", ev); bad_batches.add(cid_copy)
                        a[:] = exp                   # repair, so one hit is counted once
                del dst, g, x, b
                # recycle: free the oldest canaries and allocate new ones at once, onto the frames just freed
                for c in list(canaries)[:4]:
                    del canaries[c]
                while sum(a.nbytes for a in canaries.values()) < CANARY_MB << 20:
                    new_canary()
                cid_copy += 1
                bi += 1
                out["batches"] += 1
                out["d2h_copies"] += 1
out["bad_batches"] = len(bad_batches)
out["d2h_bad_copies"] = len(out["d2h_bad"])
out["canary_hit_count"] = len(out["canary_hits"])
out["canary_signature_words"] = sum(e["signature_words"] for e in out["canary_hits"])
out["seconds"] = round(time.time() - t0, 1)
out["ok"] = not (out["h2d_bad"] or out["d2h_bad"] or out["canary_hits"])
print(json.dumps(out), flush=True)
sys.exit(0 if out["ok"] else 1)
