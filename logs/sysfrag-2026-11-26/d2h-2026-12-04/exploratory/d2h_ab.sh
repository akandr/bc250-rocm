#!/bin/bash
# A/B of d2h_check.py on one boot: amdgpu.bc250_sysmem_frag_max=-1 (stock) and =0 (scope left as it is), N pairs,
# order alternating, one fresh process per trial, a warm-up first (capped). A trial that dies is recorded with its
# exit status; its stderr events are kept per trial. Stops at TEMP_MAX. Restores the parameter it found.
set -u
N=${N:-8}; PY=${PY:-/root/torchvenv/bin/python}; TEMP_MAX=${TEMP_MAX:-80000}
HERE=$(cd "$(dirname "$0")" && pwd); P=/sys/module/amdgpu/parameters
D=${OUT:-$HERE/d2h-ab}; mkdir -p "$D"; : > "$D/trials.jsonl"; L=$D/run.log; : > $L
BEFORE=$(cat $P/bc250_sysmem_frag_max); trap 'echo $BEFORE > $P/bc250_sysmem_frag_max' EXIT
{ uname -r; cat /proc/cmdline; echo "booted $(uptime -s)"; grep -H . $P/bc250_* | sed "s@$P/@@"; } > "$D/params.before"
dmesg | wc -l > "$D/dmesg.before"
temp() { cat /sys/class/drm/card*/device/hwmon/hwmon*/temp1_input 2>/dev/null | head -1; }
log() { echo "$(date +%T) $*" | tee -a $L; }
run() { systemd-run --quiet --wait --pipe --slice=pilotgpu.slice -p LimitCORE=0 "$@"; }
log "booted $(uptime -s), up $(cut -d' ' -f1 /proc/uptime) s, $(temp)"
echo 0 > $P/bc250_sysmem_frag_max
run -E SEED=1000 -E PASSES=1 $PY $HERE/d2h_check.py > "$D/warmup.json" 2> "$D/warmup.err"; log "warm-up exit $?"
for i in $(seq 1 "$N"); do
  if [ $((i % 2)) = 1 ]; then order="-1 0"; else order="0 -1"; fi
  for cap in $order; do
    t=$(temp); if [ -n "$t" ] && [ "$t" -ge "$TEMP_MAX" ]; then log "STOP hot $t"; break 2; fi
    echo "$cap" > $P/bc250_sysmem_frag_max
    line=$(run -E SEED=$i $PY $HERE/d2h_check.py 2> "$D/trial-$i-cap$cap.err"); rc=$?
    if [ -n "$line" ]; then
      echo "{\"cap\": $cap, \"exit\": $rc, \"temp\": ${t:-null}, ${line#\{}" >> "$D/trials.jsonl"
    else
      echo "{\"cap\": $cap, \"exit\": $rc, \"temp\": ${t:-null}, \"died\": true, \"seed\": $i}" >> "$D/trials.jsonl"
    fi
    log "pair $i cap $cap exit $rc $(echo "$line" | grep -oE '"(h2d_bad|d2h_bad_copies|canary_hit_count|canary_signature_words)": [0-9]+' | tr '\n' ' ') $( [ -z "$line" ] && echo "DIED: $(grep -v '^{' "$D/trial-$i-cap$cap.err" | tail -1)")"
  done
done
dmesg | tail -n +$(( $(cat "$D/dmesg.before") + 1 )) > "$D/dmesg.during"
log "kernel lines during the run: $(wc -l < "$D/dmesg.during"); D2H-AB DONE $(temp)"
