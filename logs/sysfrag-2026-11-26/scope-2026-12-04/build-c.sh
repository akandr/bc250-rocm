#!/bin/bash
# Build C: fresh 7.3.4 tree, README step 1, apply_sysfrag_cap.py (as in PR #3), then akandr's apply_sysfrag_scope.py.
set -euo pipefail
W=/root/sysfrag-validate; S=$W/linux-7.3.4; A=$S/drivers/gpu/drm/amd/amdgpu; KREL=$(uname -r); D=$W/scope
cd $W
echo "== $(date +%T) back to README + cap (drop the refrag diagnostic)"
cp $W/vm_pt.c.cap $A/amdgpu_vm_pt.c
cp $A/amdgpu_vm.h $D/vm.h.before; cp $A/amdgpu_vm.c $D/vm.c.before
echo "== $(date +%T) apply_sysfrag_scope.py (twice)"
python3 $D/apply_sysfrag_scope.py $S; python3 $D/apply_sysfrag_scope.py $S
{ diff -u $D/vm.h.before $A/amdgpu_vm.h; diff -u $D/vm.c.before $A/amdgpu_vm.c; diff -u $W/vm_pt.c.cap $A/amdgpu_vm_pt.c; } > $D/apply_sysfrag_scope.diff || true
echo "== $(date +%T) build C (README + cap + scope)"
nice -n 19 make -C /usr/src/kernels/$KREL M=$A -j4 modules > $D/buildC.log 2>&1
echo "warnings/errors in C: $(grep -c -E "warning:|error:" $D/buildC.log)"; grep -E "warning:|error:" $D/buildC.log || true
cp $A/amdgpu.ko $W/amdgpu-C.ko
modinfo -p $W/amdgpu-C.ko | grep bc250
echo "== $(date +%T) BUILD-C DONE"
