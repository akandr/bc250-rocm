#!/bin/bash
# Box 4, PR #3 follow-up: akandr's bc250_sysmem_frag_scope on our loops, three arms per round, order rotating:
#   off = frag_max -1 (stock) | s0 = frag_max 0, scope 0 (the PR's global cap) | s1 = frag_max 0, scope 1 (SVM only)
# Parts: (1) the shipped synthetic check, (2) input_truth = exact checksum of each batch on arrival (the loop that
# found it), (3) conv1_truth (GPU vs CPU first convolution) + val_repeat (12 passes bit-identical), (4) one training
# run per arm, s1 and off (saved-weights sha256 against each other and the 26 Nov runs). Stops at TEMP_MAX.
set -u
P=/sys/module/amdgpu/parameters; PY=/root/torchvenv/bin/python; W=/root/job/results/kwcnn/kw_cnn.pt; J=/root/job
CHECK=/root/sysfrag-validate/pr/scripts/sysfrag_check.py; O=${OUT:-/root/sysfrag-validate/scope/ab}; TEMP_MAX=${TEMP_MAX:-80000}
N1=${N1:-8}; N2=${N2:-8}; N3=${N3:-4}
mkdir -p $O; L=$O/run.log; : > $L
[ -e $P/bc250_sysmem_frag_scope ] || { echo "no bc250_sysmem_frag_scope" | tee -a $L; exit 2; }
M0=$(cat $P/bc250_sysmem_frag_max); S0=$(cat $P/bc250_sysmem_frag_scope)
trap 'echo $M0 > $P/bc250_sysmem_frag_max; echo $S0 > $P/bc250_sysmem_frag_scope' EXIT
echo 3 > $P/bc250_flush_by_runlist
{ uname -r; cat /proc/cmdline; echo "booted $(uptime -s)"; cat /sys/module/amdgpu/srcversion; grep -H . $P/bc250_* | sed "s@$P/@@"; } > $O/params.before
dmesg | wc -l > $O/dmesg.before
temp() { cat /sys/class/drm/card*/device/hwmon/hwmon*/temp1_input 2>/dev/null | head -1; }
hot() { t=$(temp); [ -n "$t" ] && [ "$t" -ge "$TEMP_MAX" ] && { echo "$(date +%T) STOP hot $t" >> $L; exit 3; }; return 0; }
arm() { case $1 in off) echo -1 > $P/bc250_sysmem_frag_max; echo 0 > $P/bc250_sysmem_frag_scope;;
                   s0) echo 0 > $P/bc250_sysmem_frag_max; echo 0 > $P/bc250_sysmem_frag_scope;;
                   s1) echo 0 > $P/bc250_sysmem_frag_max; echo 1 > $P/bc250_sysmem_frag_scope;; esac; }
order() { case $(( $1 % 3 )) in 1) echo "off s0 s1";; 2) echo "s1 off s0";; 0) echo "s0 s1 off";; esac; }
run() { systemd-run --quiet --wait --pipe --slice=pilotgpu.slice -p LimitCORE=0 -E DATA=$J/data/kw -E WEIGHTS=$W "$@"; }
cap() { cat $P/bc250_sysfrag_capped; }
log() { echo "$(date +%T) $*" | tee -a $L; }
log "booted $(uptime -s), up $(cut -d' ' -f1 /proc/uptime) s, $(temp)"

log "part 1: synthetic check, warm-up then $N1 rounds"
arm s1; run -E SEED=1000 -E PASSES=1 $PY $CHECK > $O/p1-warmup.json 2>> $O/p1.err
for i in $(seq $N1); do for a in $(order $i); do hot; arm $a; c0=$(cap)
  line=$(run -E SEED=$i $PY $CHECK 2>> $O/p1.err)
  echo "{\"arm\": \"$a\", \"capped\": $(( $(cap) - c0 )), \"temp\": $(temp), ${line#\{}" >> $O/p1.jsonl
  log "p1 $i $a capped $(( $(cap) - c0 )) $(echo "$line" | grep -o '"bad_batches": [0-9]*')"
done; done

log "part 2: input_truth, warm-up then $N2 rounds"
arm s1; run -E PASSES=1 $PY /root/checks/alias/input_truth.py > $O/p2-warmup.json 2>> $O/p2.err
for i in $(seq $N2); do for a in $(order $i); do hot; arm $a; c0=$(cap)
  line=$(run -E PASSES=5 $PY /root/checks/alias/input_truth.py 2>> $O/p2.err)
  echo "{\"arm\": \"$a\", \"capped\": $(( $(cap) - c0 )), \"temp\": $(temp), ${line#\{}" >> $O/p2.jsonl
  log "p2 $i $a capped $(( $(cap) - c0 )) $(echo "$line" | $PY -c 'import json,sys;d=json.loads(sys.stdin.read());print("bad",len(d["bad"]),"secs",d["seconds"])')"
done; done

log "part 3: conv1_truth + val_repeat, $N3 rounds"
for i in $(seq $N3); do for a in $(order $i); do hot; arm $a; c0=$(cap)
  l1=$(run -E PASSES=5 $PY /root/checks/alias/conv1_truth.py 2>> $O/p3.err)
  l2=$(run -E PASSES=12 $PY /root/checks/alias/val_repeat.py 2>> $O/p3.err)
  echo "{\"arm\": \"$a\", \"capped\": $(( $(cap) - c0 )), \"conv1\": $l1, \"val\": $l2}" >> $O/p3.jsonl
  log "p3 $i $a capped $(( $(cap) - c0 )) conv1 $(echo "$l1" | grep -o '"ok": [a-z]*') $(echo "$l1" | grep -o '"seconds": [0-9.]*') val $(echo "$l2" | grep -o '"distinct": [0-9]*') $(echo "$l2" | grep -o '"seconds": [0-9.]*')"
done; done

log "part 4: training, s1 then off"
for a in s1 off; do hot; arm $a; c0=$(cap); R=$J/results/kwcnn-scope-$a; rm -rf $R; mkdir -p $R
  systemd-run --quiet --wait --pipe --slice=pilotgpu.slice -p LimitCORE=0 -p WorkingDirectory=$R -E DATA=$J/data/kw -E OUT=$R -E AMP=off -E BN_NATIVE=0 \
    $PY $J/scripts/bench_kw_cnn.py > $R/run.log 2>&1; rc=$?
  log "p4 $a exit $rc capped $(( $(cap) - c0 )) $($PY -c "import json;d=json.load(open('$R/kw_cnn.json'));print({k:d[k] for k in ('validation_window_ap','validation_window_f1','best_step','train_s','sha256')})")"
done
dmesg | tail -n +$(( $(cat $O/dmesg.before) + 1 )) > $O/dmesg.during
log "kernel lines during the run: $(wc -l < $O/dmesg.during); SCOPE-AB DONE $(temp)"
