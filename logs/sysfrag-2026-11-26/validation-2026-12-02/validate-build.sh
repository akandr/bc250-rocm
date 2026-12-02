#!/bin/bash
# PR validation, box 4: fresh SRPM tree, README step-1 sequence, then the PR's scripts; build only, no install.
set -euo pipefail
log() { echo "== $(date '+%T') $*"; }
KREL=$(uname -r); V=7.3.4; R=200.fc44
W=/root/sysfrag-validate; PR=$W/pr; S=$W/linux-$V; OLD=/root/rocm-pilot
cd $W
log "fresh tree from $OLD/kernel-$V-$R.src.rpm"
rm -rf linux-$V
rpm2cpio $OLD/kernel-$V-$R.src.rpm | cpio -id --quiet "./linux-$V.tar.xz" "./patch-*-redhat.patch"
tar xf linux-$V.tar.xz && ( cd linux-$V && for p in ../patch-*-redhat.patch; do patch -p1 --quiet < "$p"; done )
rm -f linux-$V.tar.xz patch-*-redhat.patch
git -C $OLD/bc250-rocm log -1 --format='bc250-rocm %h %ci'; git -C $OLD/bc250-40cu-unlock log -1 --format='40cu %h %ci'
log "README step 1"
patch -d $S -p1 --forward --quiet < $OLD/bc250-40cu-unlock/patch/bc250-40cu-amdgpu.patch
python3 $OLD/bc250-rocm/scripts/apply_flush_pasid_param.py $S
python3 $OLD/bc250-rocm/scripts/apply_runlist_flush.py $S/drivers/gpu/drm/amd/amdkfd
python3 $OLD/bc250-rocm/scripts/apply_svmflush_generic.py $S/drivers/gpu/drm/amd/amdkfd
G=$S/drivers/gpu/drm/amd/amdgpu/amdgpu_vm_pt.c; cp $G $W/vm_pt.c.readme
log "PR: apply_sysfrag_cap.py (twice: second must say already applied)"
python3 $PR/scripts/apply_sysfrag_cap.py $S; python3 $PR/scripts/apply_sysfrag_cap.py $S
diff -u $W/vm_pt.c.readme $G > $W/apply_sysfrag_cap.diff || true; cp $G $W/vm_pt.c.cap
log "moved-anchor refusal on a scratch copy"
mkdir -p $W/moved/drivers/gpu/drm/amd/amdgpu; sed 's/max_frag = 31;/max_frag = 30;/' $W/vm_pt.c.readme > $W/moved/drivers/gpu/drm/amd/amdgpu/amdgpu_vm_pt.c
set +e; python3 $PR/scripts/apply_sysfrag_cap.py $W/moved; echo "exit $?"; set -e
cmp -s $W/moved/drivers/gpu/drm/amd/amdgpu/amdgpu_vm_pt.c <(sed 's/max_frag = 31;/max_frag = 30;/' $W/vm_pt.c.readme) && echo "scratch file untouched"
log "build A (README + cap) against $KREL"
nice -n 19 make -C /usr/src/kernels/$KREL M=$S/drivers/gpu/drm/amd/amdgpu -j4 modules > $W/buildA.log 2>&1
grep -E "warning|error" $W/buildA.log | head -20 || echo "no warnings or errors"
cp $S/drivers/gpu/drm/amd/amdgpu/amdgpu_vm_pt.o $W/vm_pt.o.A; cp $S/drivers/gpu/drm/amd/amdgpu/amdgpu.ko $W/amdgpu-A.ko
modinfo -p $W/amdgpu-A.ko | grep bc250
log "PR: apply_neighbour_refrag.py on top (twice)"
python3 $PR/scripts/apply_neighbour_refrag.py $S; python3 $PR/scripts/apply_neighbour_refrag.py $S
diff -u $W/vm_pt.c.cap $G > $W/apply_neighbour_refrag.diff || true
log "build B (README + cap + refrag)"
nice -n 19 make -C /usr/src/kernels/$KREL M=$S/drivers/gpu/drm/amd/amdgpu -j4 modules > $W/buildB.log 2>&1
grep -E "warning|error" $W/buildB.log | head -20 || echo "no warnings or errors"
cp $S/drivers/gpu/drm/amd/amdgpu/amdgpu_vm_pt.o $W/vm_pt.o.B; cp $S/drivers/gpu/drm/amd/amdgpu/amdgpu.ko $W/amdgpu-B.ko
modinfo -p $W/amdgpu-B.ko | grep bc250
log "VALIDATE-BUILD DONE"
