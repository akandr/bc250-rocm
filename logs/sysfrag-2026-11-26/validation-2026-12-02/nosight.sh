#!/bin/bash
# Same A/Bs with the sight container stopped (no other KFD process), then sight restarted whatever happens.
W=/root/sysfrag-validate; PR=$W/pr; P=/sys/module/amdgpu/parameters; PY=/root/torchvenv/bin/python
trap "podman start lw-sight-test >/dev/null; echo sight restarted: \$(podman ps --filter name=lw-sight-test --format {{.Status}})" EXIT
echo "== $(date +%T) stop sight"; podman stop -t 20 lw-sight-test >/dev/null
for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q /dev/kfd && echo "kfd holder: $(cat $p/cmdline | tr "\0" " " | cut -c1-80)"; done; echo "kfd holders listed above (none = alone)"
echo "== $(date +%T) sysfrag_ab.sh N=8"
systemd-run --quiet --wait --pipe --unit=pilot-job-sysfrag-ns --slice=pilotgpu.slice -p LimitCORE=0 -p WorkingDirectory=$W env PY=$PY OUT=$W/check-ab-nosight $PR/scripts/sysfrag_ab.sh | tail -4
echo "== $(date +%T) refrag_ab.sh N=8 (cap -1 for it)"
CAPWAS=$(cat $P/bc250_sysmem_frag_max); echo -1 > $P/bc250_sysmem_frag_max
systemd-run --quiet --wait --pipe --unit=pilot-job-refrag-ns --slice=pilotgpu.slice -p LimitCORE=0 -p WorkingDirectory=$W env PY=$PY OUT=$W/refrag-ab-nosight $PR/scripts/refrag_ab.sh | tail -4
echo $CAPWAS > $P/bc250_sysmem_frag_max; echo "cap $(cat $P/bc250_sysmem_frag_max) refrag $(cat $P/bc250_sysmem_refrag)"
