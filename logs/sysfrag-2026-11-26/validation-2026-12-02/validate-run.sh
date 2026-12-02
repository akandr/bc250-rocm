#!/bin/bash
# PR validation, box 4, part 2: is the running module the same vm_pt code as the fresh build; then both A/Bs as shipped.
set -uo pipefail
log() { echo "== $(date '+%T') $*"; }
KREL=$(uname -r); W=/root/sysfrag-validate; PR=$W/pr; OLD=/root/rocm-pilot/linux-7.3.4/drivers/gpu/drm/amd/amdgpu
NEW=$W/linux-7.3.4/drivers/gpu/drm/amd/amdgpu
INST=/lib/modules/$KREL/kernel/drivers/gpu/drm/amd/amdgpu/amdgpu.ko.xz
P=/sys/module/amdgpu/parameters; PY=/root/torchvenv/bin/python

log "is the installed module the one loaded, and built from the running tree?"
echo "loaded srcversion    $(cat /sys/module/amdgpu/srcversion)"
echo "installed srcversion $(modinfo -F srcversion $INST)"
echo "installed sha  $(xz -dc $INST | sha256sum | cut -c1-16)  running tree amdgpu.ko $(sha256sum $OLD/amdgpu.ko | cut -c1-16)"
log "source: fresh tree (README + PR scripts) vs running tree, amdgpu_vm_pt.c"
diff -u $OLD/amdgpu_vm_pt.c $NEW/amdgpu_vm_pt.c > $W/vm_pt.c.running-vs-fresh.diff; echo "diff lines: $(grep -c '^[-+][^-+]' $W/vm_pt.c.running-vs-fresh.diff)"
grep '^[-+][^-+]' $W/vm_pt.c.running-vs-fresh.diff
log "object code: amdgpu_vm_pt.o, running tree vs fresh build B (cap + refrag)"
for sec in .text .rodata .data .bss; do
  a=$(objcopy -O binary -j $sec $OLD/amdgpu_vm_pt.o /dev/stdout 2>/dev/null | sha256sum | cut -c1-16)
  b=$(objcopy -O binary -j $sec $W/vm_pt.o.B /dev/stdout 2>/dev/null | sha256sum | cut -c1-16)
  echo "$sec running $a fresh $b $([ "$a" = "$b" ] && echo SAME || echo DIFFERENT)"
done
r1=$(readelf -rW $OLD/amdgpu_vm_pt.o | grep -A100000 "'.rela.text'" | awk 'NF>=5{print $1,$3,$5,$7}' | sha256sum | cut -c1-16)
r2=$(readelf -rW $W/vm_pt.o.B | grep -A100000 "'.rela.text'" | awk 'NF>=5{print $1,$3,$5,$7}' | sha256sum | cut -c1-16)
echo ".rela.text running $r1 fresh $r2 $([ "$r1" = "$r2" ] && echo SAME || echo DIFFERENT)"
echo "fresh A params:"; modinfo -p $W/amdgpu-A.ko | grep bc250
echo "fresh B params:"; modinfo -p $W/amdgpu-B.ko | grep bc250
echo "running params:"; grep -H . $P/bc250_sysmem_frag_max $P/bc250_sysmem_refrag | sed "s@$P/@@"; cat /proc/cmdline | grep -o 'amdgpu.bc250_sysmem_frag_max=[^ ]*'

log "sysfrag_ab.sh as shipped (N=8, CAP=0)"
cd $W && systemd-run --quiet --wait --pipe --unit=pilot-job-sysfrag-ab --slice=pilotgpu.slice -p LimitCORE=0 -p WorkingDirectory=$W \
  env PY=$PY OUT=$W/check-ab $PR/scripts/sysfrag_ab.sh
echo "cap after run: $(cat $P/bc250_sysmem_frag_max)"

log "refrag_ab.sh as shipped (N=8), cap set to -1 for it and back to 0 after"
CAPWAS=$(cat $P/bc250_sysmem_frag_max); echo -1 > $P/bc250_sysmem_frag_max
systemd-run --quiet --wait --pipe --unit=pilot-job-refrag-ab --slice=pilotgpu.slice -p LimitCORE=0 -p WorkingDirectory=$W \
  env PY=$PY OUT=$W/refrag-ab $PR/scripts/refrag_ab.sh
echo $CAPWAS > $P/bc250_sysmem_frag_max
echo "cap after run: $(cat $P/bc250_sysmem_frag_max), refrag after run: $(cat $P/bc250_sysmem_refrag)"
log "VALIDATE-RUN DONE"
