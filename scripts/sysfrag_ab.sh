#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Assisted-by: Claude (Anthropic)
# A/B of the system-memory fragment cap (scripts/apply_sysfrag_cap.py) on one boot: scripts/sysfrag_check.py with
# amdgpu.bc250_sysmem_frag_max=-1 (stock) and =CAP, N pairs, one fresh process per trial, the order alternating
# within pairs. A warm-up run first, so MIOpen's one-time tuning of the check's shapes lands in no arm. Stops if the
# GPU reaches TEMP_MAX millidegrees. Leaves the parameter at its value from before the run. The cap's scope
# (amdgpu.bc250_sysmem_frag_scope, default 1 = SVM only) is left as it is and recorded in params.before.
# CHECK=scripts/sysfrag_d2h_check.py runs the device-to-host check instead (same loop, plus copies back to the host
# and canaries); its counts of wrong copies and canary hits are added to the summary. A trial whose process dies
# before printing its result (a misdirected write can corrupt malloc's own bookkeeping) is recorded as died, counted
# as a wrong process, and its exit status kept; each trial's stderr goes to check.err under a "# pair/cap" line.
#
# Usage, as root on the board: [N=8] [CAP=0] [PY=python3] [CHECK=script] [OUT=dir] [TEMP_MAX=80000] scripts/sysfrag_ab.sh
set -u
N=${N:-8}; CAP=${CAP:-0}; PY=${PY:-python3}; TEMP_MAX=${TEMP_MAX:-80000}
HERE=$(cd "$(dirname "$0")" && pwd); CHECK=${CHECK:-$HERE/sysfrag_check.py}
P=/sys/module/amdgpu/parameters
[ -e $P/bc250_sysmem_frag_max ] || { echo "amdgpu has no bc250_sysmem_frag_max: build with scripts/apply_sysfrag_cap.py"; exit 2; }
BOOT=$(cut -c1-8 /proc/sys/kernel/random/boot_id)
D=${OUT:-logs/sysfrag/ab-cap$CAP-$BOOT}; mkdir -p "$D"; : > "$D/trials.jsonl"
BEFORE=$(cat $P/bc250_sysmem_frag_max)
trap 'echo $BEFORE > $P/bc250_sysmem_frag_max' EXIT
temp() { cat /sys/class/drm/card*/device/hwmon/hwmon*/temp1_input 2>/dev/null | head -1; }
grep -H . $P/bc250_* $P/gpu_recovery 2>/dev/null | sed "s@$P/@@" > "$D/params.before"
{ uname -r; cat /proc/cmdline; uptime -s; } >> "$D/params.before"
dmesg | wc -l > "$D/dmesg.before"

echo "$(date +%T) warm-up"
echo "$CAP" > $P/bc250_sysmem_frag_max
SEED=1000 PASSES=1 $PY "$CHECK" > "$D/warmup.json" 2> "$D/warmup.err"
for i in $(seq 1 "$N"); do
  if [ $((i % 2)) = 1 ]; then order="-1 $CAP"; else order="$CAP -1"; fi
  for cap in $order; do
    t=$(temp); if [ -n "$t" ] && [ "$t" -ge "$TEMP_MAX" ]; then echo "stopped: GPU at $t"; break 2; fi
    echo "$cap" > $P/bc250_sysmem_frag_max
    c0=$(cat $P/bc250_sysfrag_capped)
    echo "# pair $i cap $cap" >> "$D/check.err"
    line=$(SEED=$i $PY "$CHECK" 2>> "$D/check.err"); rc=$?
    head="{\"cap\": $cap, \"capped\": $(( $(cat $P/bc250_sysfrag_capped) - c0 )), \"temp\": ${t:-null}, \"exit\": $rc"
    case "$line" in
      \{*\}) echo "$head, ${line#\{}" >> "$D/trials.jsonl"
             echo "$(date +%T) pair $i cap $cap: $(echo "$line" | grep -o '"bad_batches": [0-9]*'), temp ${t:-?}" ;;
      *) echo "$head, \"seed\": $i, \"died\": true, \"ok\": false, \"bad_batches\": 0, \"batches\": 0, \"seconds\": null}" >> "$D/trials.jsonl"
         echo "$(date +%T) pair $i cap $cap: DIED, exit $rc, temp ${t:-?}" ;;
    esac
  done
done
dmesg | tail -n +$(( $(cat "$D/dmesg.before") + 1 )) > "$D/dmesg.during"
$PY - "$D/trials.jsonl" <<'PYEOF' | tee "$D/summary.txt"
import json, sys
arms = {}
for l in open(sys.argv[1]):
    d = json.loads(l)
    a = arms.setdefault(d["cap"], {"procs": 0, "bad_procs": 0, "died": 0, "bad_batches": 0, "batches": 0, "secs": [],
                                   "d2h": 0, "d2h_procs": 0, "hits": 0, "hit_procs": 0, "has_d2h": False})
    a["procs"] += 1; a["bad_procs"] += not d["ok"]; a["died"] += bool(d.get("died"))
    a["bad_batches"] += d["bad_batches"]; a["batches"] += d["batches"]
    if d["seconds"] is not None:
        a["secs"].append(d["seconds"])
    if "d2h_bad_copies" in d:
        a["has_d2h"] = True
        a["d2h"] += d["d2h_bad_copies"]; a["d2h_procs"] += d["d2h_bad_copies"] > 0
        a["hits"] += d["canary_hit_count"]; a["hit_procs"] += d["canary_hit_count"] > 0
for cap, a in sorted(arms.items()):
    s = sorted(a["secs"])
    line = ("bc250_sysmem_frag_max=%-3s %d of %d processes with a wrong batch, %d of %d batches wrong, median %s s"
            % (cap, a["bad_procs"], a["procs"], a["bad_batches"], a["batches"],
               "%.1f" % s[len(s) // 2] if s else "-"))
    if a["has_d2h"]:
        line += ("; device-to-host copies wrong in %d of %d processes (%d copies), canaries hit in %d of %d (%d hits)"
                 % (a["d2h_procs"], a["procs"], a["d2h"], a["hit_procs"], a["procs"], a["hits"]))
    if a["died"]:
        line += "; %d died before reporting (counted as wrong, batches not counted)" % a["died"]
    print(line)
PYEOF
echo "kernel lines during the run: $(wc -l < "$D/dmesg.during")"
