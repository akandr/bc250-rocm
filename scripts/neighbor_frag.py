#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (c) 2026 VoodooMods LLC
# Assisted-by: Claude (Anthropic)
"""Stale-neighbour-fragment test on a saved ftrace capture.

Hypothesis B: after a partial clear / remap inside a fragment block, the untouched neighbour PTEs still carry the
old fragment field, so the GPU can build a big translation from a neighbour and reach the moved page's old frame.
No TLB flush can help with that, because the entry is rebuilt from the page table after the flush.

For each sampled wrong chunk of the caught batch: the page's own last PTE write, and every neighbour whose last
write (valid, fragment f) puts the page inside its aligned 2^f block; the frame that neighbour implies for the page
(neighbour frame + offset), against the page's frame at the earlier copy whose bytes arrived.
Then, over the whole copied range of the bad batch: pages covered by a stale neighbour fragment vs pages wrong.

Usage, on the files in logs/sysfrag-2026-11-26/pte-trace/ (reproduces neighbor-frag.txt there):
  xz -dk caught-trace.txt.xz && neighbor_frag.py caught-trace.txt caught.jsonl
"""
import json, re, sys
from collections import defaultdict

trace, caught = sys.argv[1], sys.argv[2]
ev = [json.loads(l) for l in open(caught) if '"hits"' in l][0]
SEQ = ev["seq"]

head = re.compile(r"^\s*(\S+)-(\d+)\s+\[(\d+)\]\s+\S+\s+(\d+\.\d+):\s+([A-Za-z0-9_]+):?\s?(.*)$")
lines = open(trace).read().split("\n")
events = []          # (ts, st, en, flags, incr, dst, pid)
marks = {}           # seq -> (ts_copy, lo, hi)
i = 0
while i < len(lines):
    m = head.match(lines[i])
    if not m:
        i += 1
        continue
    ts, name, rest = float(m[4]), m[5], m[6]
    if name == "amdgpu_vm_update_ptes":
        mm = re.search(r"pid:(\d+) vm_ctx:0x([0-9a-f]+) start:0x([0-9a-f]+) end:0x([0-9a-f]+), flags:0x([0-9a-f]+), incr:(\d+)", rest)
        dst = [int(x, 16) for x in re.findall(r"0x([0-9a-f]+)", rest.split("dst:", 1)[1])]
        j = i + 1
        while j < len(lines) and not head.match(lines[j]):
            dst += [int(x, 16) for x in re.findall(r"0x([0-9a-f]+)", lines[j])]
            j += 1
        events.append((ts, int(mm[3], 16), int(mm[4], 16), int(mm[5], 16), int(mm[6]), dst, int(mm[1]), mm[2]))
        i = j
        continue
    if name == "tracing_mark_write":
        mk = re.match(r"PB copy seq=(\d+) lo=0x([0-9a-f]+) hi=0x([0-9a-f]+)", rest)
        if mk:
            marks[int(mk[1])] = (ts, int(mk[2], 16), int(mk[3], 16))
    i += 1

T = marks[SEQ][0]
state = {}   # page -> (ts, frag, valid, frame or None)
for ts, st, en, fl, inc, dst, pid, ctx in events:
    if ts > T + 0.0005 or pid == 0:   # include the map issued just after the copy marker (same batch)
        continue
    frag = (fl >> 7) & 0x1f
    valid = fl & 1
    step = max(1, inc // 4096)
    for k, p in enumerate(range(st, en)):
        fr = None
        if valid:
            if k < len(dst):
                fr = dst[k] >> 12
            elif dst and frag > 0:
                fr = (dst[0] >> 12) + k * step   # fragment writes are contiguous by construction
        state[p] = (ts, frag, valid, fr)


def covering(p):
    """Neighbours whose fragment block contains p and were written before p's own last write."""
    own = state.get(p)
    out = []
    for f in range(1, 10):
        base = (p >> f) << f
        for q in range(base, base + (1 << f)):
            if q == p or q not in state:
                continue
            tq, fq, vq, frq = state[q]
            if not vq or fq != f:
                continue
            if own is not None and tq >= own[0]:
                continue
            out.append((q, f, tq, None if frq is None else frq + (p - q)))
    return out


print("bad batch seq", SEQ, "copy at", T)
for h in ev["hits"]:
    p = int(h["should_va"], 16) >> 12
    old = h["should_pfn_when_last_copied"]
    cov = covering(p)
    implied = sorted({c[3] for c in cov if c[3] is not None})
    print("page %#x own %s | old frame %s | stale neighbours %d (frags %s) imply %s -> %s"
          % (p, state.get(p), old, len(cov), sorted({c[1] for c in cov}), implied[:4],
             "MATCH old" if old and old[0] in implied else "no match"))

# whole copied range of the bad batch
lo, hi = marks[SEQ][1], marks[SEQ][2]
b0 = int(ev["b"][0], 16)
bad_lo, bad_hi = b0 + ev["first_byte"], b0 + ev["last_byte"]
pages = range(lo >> 12, (hi >> 12) + 1)
cov_pages = [p for p in pages if covering(p)]
cov_in_bad = [p for p in cov_pages if (bad_lo >> 12) <= p <= (bad_hi >> 12)]
print("copied pages", len(pages), "| covered by a stale neighbour fragment", len(cov_pages),
      "| of those inside the wrong span", len(cov_in_bad),
      "| wrong span pages", (bad_hi >> 12) - (bad_lo >> 12) + 1, "| wrong chunks", ev["chunks"], "(~%d pages)" % round(ev["chunks"] / 4))
print("covered pages outside the wrong span:", [hex(p) for p in cov_pages if p not in cov_in_bad][:20])
