#!/bin/bash
set -euo pipefail
W=/root/sysfrag-validate; PR=$W/pr; S=$W/linux-7.3.4; G=$S/drivers/gpu/drm/amd/amdgpu/amdgpu_vm_pt.c; KREL=$(uname -r)
echo "== $(date +%T) PR: apply_neighbour_refrag.py on top (twice)"
python3 $PR/scripts/apply_neighbour_refrag.py $S; python3 $PR/scripts/apply_neighbour_refrag.py $S
diff -u $W/vm_pt.c.cap $G > $W/apply_neighbour_refrag.diff || true
echo "== $(date +%T) build B (README + cap + refrag)"
nice -n 19 make -C /usr/src/kernels/$KREL M=$S/drivers/gpu/drm/amd/amdgpu -j4 modules > $W/buildB.log 2>&1
echo "warnings/errors in B: $(grep -c -E "warning:|error:" $W/buildB.log)"; grep -E "CC.*amdgpu_vm_pt|warning:|error:" $W/buildB.log
cp $S/drivers/gpu/drm/amd/amdgpu/amdgpu_vm_pt.o $W/vm_pt.o.B; cp $S/drivers/gpu/drm/amd/amdgpu/amdgpu.ko $W/amdgpu-B.ko
modinfo -p $W/amdgpu-B.ko | grep bc250
echo "== $(date +%T) BUILD-B DONE"
