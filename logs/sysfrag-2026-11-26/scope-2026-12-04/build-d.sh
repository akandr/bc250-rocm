#!/bin/bash
# Build D: the PR's final apply_sysfrag_cap.py (cap + scope, default 1) on the README-only sources; once fresh, once on a
# tree that has the first version of the cap; both must give the same files.
set -euo pipefail
W=/root/sysfrag-validate; S=$W/linux-7.3.4; A=$S/drivers/gpu/drm/amd/amdgpu; D=$W/scope; KREL=$(uname -r); PR=$W/pr
echo "== $(date +%T) upgrade path: tree with the first cap"
cp $W/vm_pt.c.cap $A/amdgpu_vm_pt.c; cp $D/vm.h.before $A/amdgpu_vm.h; cp $D/vm.c.before $A/amdgpu_vm.c
python3 $PR/scripts/apply_sysfrag_cap.py $S; python3 $PR/scripts/apply_sysfrag_cap.py $S
mkdir -p $D/up; cp $A/amdgpu_vm_pt.c $A/amdgpu_vm.h $A/amdgpu_vm.c $D/up/
echo "== $(date +%T) fresh path: README only"
cp $W/vm_pt.c.readme $A/amdgpu_vm_pt.c; cp $D/vm.h.before $A/amdgpu_vm.h; cp $D/vm.c.before $A/amdgpu_vm.c
python3 $PR/scripts/apply_sysfrag_cap.py $S; python3 $PR/scripts/apply_sysfrag_cap.py $S
for f in amdgpu_vm_pt.c amdgpu_vm.h amdgpu_vm.c; do cmp $A/$f $D/up/$f && echo "$f: fresh == upgraded"; done
{ diff -u $W/vm_pt.c.readme $A/amdgpu_vm_pt.c; diff -u $D/vm.h.before $A/amdgpu_vm.h; diff -u $D/vm.c.before $A/amdgpu_vm.c; } > $D/apply_sysfrag_cap-final.diff || true
echo "== $(date +%T) build D"
nice -n 19 make -C /usr/src/kernels/$KREL M=$A -j4 modules > $D/buildD.log 2>&1
echo "warnings/errors in D: $(grep -c -E "warning:|error:" $D/buildD.log)"; grep -E "warning:|error:" $D/buildD.log || true
cp $A/amdgpu.ko $W/amdgpu-D.ko; modinfo -p $W/amdgpu-D.ko | grep -E "frag|sysfrag"
echo "== $(date +%T) BUILD-D DONE"
