#!/usr/bin/env python3
"""EXPERIMENT (on top of apply_sysfrag_cap.py): bc250_sysmem_frag_scope. 0 = the cap applies to every
system-memory PTE (as in the PR); 1 = only to updates made without a TTM resource (the KFD SVM path,
kfd_svm.c svm_range_map_to_gpu), leaving GTT BO mappings at stock fragments."""
import os, sys
t = sys.argv[1]
h = os.path.join(t, "drivers/gpu/drm/amd/amdgpu/amdgpu_vm.h")
c = os.path.join(t, "drivers/gpu/drm/amd/amdgpu/amdgpu_vm.c")
p = os.path.join(t, "drivers/gpu/drm/amd/amdgpu/amdgpu_vm_pt.c")
def sub(path, old, new):
    s = open(path).read()
    if new in s: print("already:", path); return
    assert s.count(old) == 1, (path, s.count(old), old[:60])
    open(path, "w").write(s.replace(old, new, 1)); print("patched:", path)
sub(h, "\tdma_addr_t *pages_addr;\n", "\tdma_addr_t *pages_addr;\n\n\t/* BC-250 experiment: update made without a TTM resource (KFD SVM) */\n\tbool bc250_no_res;\n")
sub(c, "\tparams.pages_addr = pages_addr;\n\tparams.unlocked = unlocked;\n", "\tparams.pages_addr = pages_addr;\n\tparams.bc250_no_res = !res;\n\tparams.unlocked = unlocked;\n")
sub(p, "static int bc250_sysfrag_capped;\n",
       "static int bc250_sysfrag_capped;\n"
       "static int bc250_sysmem_frag_scope;\n"
       "module_param(bc250_sysmem_frag_scope, int, 0644);\n"
       "MODULE_PARM_DESC(bc250_sysmem_frag_scope, \"BC-250 experiment: 0 = cap all system-memory PTEs, 1 = only updates without a TTM resource (SVM)\");\n")
sub(p, "\tif (READ_ONCE(bc250_sysmem_frag_max) >= 0 && (flags & AMDGPU_PTE_SYSTEM) &&\n",
       "\tif (READ_ONCE(bc250_sysmem_frag_max) >= 0 && (flags & AMDGPU_PTE_SYSTEM) &&\n"
       "\t    (!READ_ONCE(bc250_sysmem_frag_scope) || params->bc250_no_res) &&\n")
