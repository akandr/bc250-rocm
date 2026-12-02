#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (c) 2026 VoodooMods LLC
# Assisted-by: Claude (Anthropic)
# DIAGNOSTIC ONLY: A/B of the neighbour-refrag experiment (scripts/apply_neighbour_refrag.py, not a fix) on one
# boot: scripts/sysfrag_check.py with amdgpu.bc250_sysmem_refrag=0 (stock) and =1, the fragment cap at -1 (stock)
# in both arms, N pairs, one fresh process per trial, the order alternating within pairs, a warm-up first. Records
# the refrag counters per trial. Stops if the GPU reaches TEMP_MAX millidegrees. Leaves the parameter at its value
# from before the run. It refuses to start unless the cap is at -1, so while it runs other GPU work on the board
# has no cap, and in the stock arms no refrag either: it can get wrong copies too.
#
# Usage, as root on the board: [N=8] [PY=python3] [OUT=dir] [TEMP_MAX=80000] scripts/refrag_ab.sh
set -u
N=${N:-8}; PY=${PY:-python3}; TEMP_MAX=${TEMP_MAX:-80000}
HERE=$(cd "$(dirname "$0")" && pwd); CHECK=${CHECK:-$HERE/sysfrag_check.py}
P=/sys/module/amdgpu/parameters
[ -e $P/bc250_sysmem_refrag ] || { echo "amdgpu has no bc250_sysmem_refrag: build with scripts/apply_neighbour_refrag.py"; exit 2; }
[ "$(cat $P/bc250_sysmem_frag_max 2>/dev/null || echo -1)" = "-1" ] || { echo "fragment cap is on; set bc250_sysmem_frag_max=-1"; exit 2; }
BOOT=$(cut -c1-8 /proc/sys/kernel/random/boot_id)
D=${OUT:-logs/refrag/ab-$BOOT}; mkdir -p "$D"; : > "$D/trials.jsonl"
BEFORE=$(cat $P/bc250_sysmem_refrag)
trap 'echo $BEFORE > $P/bc250_sysmem_refrag' EXIT
temp() { cat /sys/class/drm/card*/device/hwmon/hwmon*/temp1_input 2>/dev/null | head -1; }
cnt() { echo "$(cat $P/bc250_refrag_calls) $(cat $P/bc250_refrag_cleared) $(cat $P/bc250_refrag_skipped) $(cat $P/bc250_refrag_wide)"; }
grep -H . $P/bc250_* $P/gpu_recovery 2>/dev/null | sed "s@$P/@@" > "$D/params.before"
{ uname -r; cat /proc/cmdline; uptime -s; } >> "$D/params.before"
dmesg | wc -l > "$D/dmesg.before"

echo "$(date +%T) warm-up"
echo 1 > $P/bc250_sysmem_refrag
SEED=1000 PASSES=1 $PY "$CHECK" > "$D/warmup.json" 2> "$D/warmup.err"
for i in $(seq 1 "$N"); do
  if [ $((i % 2)) = 1 ]; then order="0 1"; else order="1 0"; fi
  for arm in $order; do
    t=$(temp); if [ -n "$t" ] && [ "$t" -ge "$TEMP_MAX" ]; then echo "stopped: GPU at $t"; break 2; fi
    echo "$arm" > $P/bc250_sysmem_refrag
    read c0 k0 s0 w0 <<< "$(cnt)"
    line=$(SEED=$i $PY "$CHECK" 2>> "$D/check.err")
    read c1 k1 s1 w1 <<< "$(cnt)"
    echo "{\"refrag\": $arm, \"calls\": $((c1-c0)), \"cleared\": $((k1-k0)), \"skipped\": $((s1-s0)), \"wide\": $((w1-w0)), \"temp\": ${t:-null}, ${line#\{}" >> "$D/trials.jsonl"
    echo "$(date +%T) pair $i refrag $arm: $(echo "$line" | grep -o '"bad_batches": [0-9]*'), cleared $((k1-k0)), temp ${t:-?}"
  done
done
dmesg | tail -n +$(( $(cat "$D/dmesg.before") + 1 )) > "$D/dmesg.during"
$PY - "$D/trials.jsonl" <<'PYEOF' | tee "$D/summary.txt"
import json, sys
arms = {}
for l in open(sys.argv[1]):
    d = json.loads(l)
    a = arms.setdefault(d["refrag"], {"procs": 0, "bad_procs": 0, "bad_batches": 0, "batches": 0, "secs": [], "cleared": 0, "skipped": 0, "wide": 0})
    a["procs"] += 1; a["bad_procs"] += not d["ok"]; a["bad_batches"] += d["bad_batches"]
    a["batches"] += d["batches"]; a["secs"].append(d["seconds"])
    for k in ("cleared", "skipped", "wide"):
        a[k] += d[k]
for arm, a in sorted(arms.items()):
    s = sorted(a["secs"])
    print("bc250_sysmem_refrag=%d %d of %d processes with a wrong batch, %d of %d batches wrong, median %.1f s, "
          "neighbours cleared %d, skipped %d, wide %d"
          % (arm, a["bad_procs"], a["procs"], a["bad_batches"], a["batches"], s[len(s) // 2], a["cleared"], a["skipped"], a["wide"]))
PYEOF
echo "kernel lines during the run: $(wc -l < "$D/dmesg.during")"
