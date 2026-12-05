#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Assisted-by: Claude (Anthropic)
"""Add the bc250_sysmem_frag_max and bc250_sysmem_frag_scope module parameters to the amdgpu VM code of a kernel tree.

On the BC-250, host-to-device copies of pageable memory can arrive silently wrong, and device-to-host copies can
write part of their data into other memory of the process, with no fault and no kernel message
(logs/sysfrag-2026-11-26/). SVM maps physically contiguous host pages with fragment PTEs (one PTE that
claims a 2^n-page block). When part of such a block is unmapped and remapped, only that part's PTEs are rewritten;
the other PTEs of the block keep their old fragment field, so a page-table walk through any of them builds the
whole-block translation and sends the remapped pages' reads and writes to their old frames. A TLB flush cannot
help, because the translation is rebuilt from the page table. With no fragment on system-memory PTEs, no PTE claims
a block.

This caps the fragment that amdgpu_vm_pte_fragment() picks for PTEs with AMDGPU_PTE_SYSTEM on PCI device 0x13FE.
bc250_sysmem_frag_max: default -1 = stock behaviour, so amdgpu.bc250_sysmem_frag_max=0 on the kernel command line
turns it on (every capped PTE a plain 4 KiB entry) and the stock behaviour stays one boot argument away.
bc250_sysmem_frag_scope (akandr's, logs/sysfrag-2026-11-26/scope-2026-12-04/): default 1 = cap only updates made
without a TTM resource, which is the KFD SVM path (kfd_svm.c svm_range_map_to_gpu); buffer-object mappings (GTT,
userptr) keep stock fragments. They are mapped and unmapped whole, and when a BO mapping is split the pieces left
on either side are rewritten within their own bounds (amdgpu_vm_bo_clear_mappings), so they don't leave a stale
fragment the way a partial SVM unmap does. Model weights in GTT (llama.cpp) keep their speed. 0 = cap every
system-memory PTE, as the first version of this script did. VRAM mappings are never touched.

Both parameters are 0644 so an A/B can switch them on a running system (scripts/sysfrag_ab.sh); a new value
applies to mappings made after it. Read-only counter bc250_sysfrag_capped: fragment decisions the cap changed (it
counts only mappings without a pages_addr array, so it undercounts; it is a liveness check, not a total).
Idempotent, and a tree patched by the earlier version (cap only) gets the scope added; refuses to touch any file
if an anchor has moved.

Usage: apply_sysfrag_cap.py <kernel tree>
"""
import os
import sys

if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
    sys.exit("usage: apply_sysfrag_cap.py <kernel tree>")
d = os.path.join(sys.argv[1], "drivers/gpu/drm/amd/amdgpu")
files = {k: os.path.join(d, k) for k in ("amdgpu_vm_pt.c", "amdgpu_vm.h", "amdgpu_vm.c")}
for f in files.values():
    if not os.path.exists(f):
        sys.exit("not a kernel tree: %s is missing" % f)
src = {k: open(f, newline="").read() for k, f in files.items()}
new = dict(src)

# Each step: (file, marker that shows it is applied, anchor, text inserted, before or after the anchor).
cap_anchor = ("\tif (params->adev->asic_type < CHIP_VEGA10)\n"
              "\t\tmax_frag = params->adev->vm_manager.fragment_size;\n"
              "\telse\n"
              "\t\tmax_frag = 31;\n")
cond = "\tif (READ_ONCE(bc250_sysmem_frag_max) >= 0 && (flags & AMDGPU_PTE_SYSTEM) &&\n"
steps = [
    # 1. the cap (the first version of this script)
    ("amdgpu_vm_pt.c", "bc250_sysmem_frag_max", "static void amdgpu_vm_pte_fragment(struct amdgpu_vm_update_params *params,\n",
     "/* BC-250: cap the fragment of system-memory PTEs (-1 = stock). */\n"
     "static int bc250_sysmem_frag_max = -1;\n"
     "module_param(bc250_sysmem_frag_max, int, 0644);\n"
     "MODULE_PARM_DESC(bc250_sysmem_frag_max, \"BC-250: cap the PTE fragment of system-memory mappings "
     "(-1 = stock, 0 = 4 KiB entries only)\");\n"
     "static int bc250_sysfrag_capped;\n"
     "module_param(bc250_sysfrag_capped, int, 0444);\n\n", "before"),
    ("amdgpu_vm_pt.c", cond, cap_anchor,
     "\n" + cond +
     "\t    params->adev->pdev && params->adev->pdev->device == 0x13FE &&\n"
     "\t    max_frag > (unsigned int)READ_ONCE(bc250_sysmem_frag_max)) {\n"
     "\t\tunsigned int frag_cap = READ_ONCE(bc250_sysmem_frag_max);\n"
     "\t\tunsigned int want = min_t(unsigned int, ffs(start) - 1, fls64(end - start) - 1);\n"
     "\n"
     "\t\tif (!params->pages_addr && want > frag_cap)\n"
     "\t\t\tbc250_sysfrag_capped++;\n"
     "\t\tmax_frag = frag_cap;\n"
     "\t}\n", "after"),
    # 2. the scope (akandr's): which system-memory updates the cap applies to
    ("amdgpu_vm.h", "bc250_no_res", "\tdma_addr_t *pages_addr;\n",
     "\n\t/* BC-250: update made without a TTM resource (KFD SVM) */\n\tbool bc250_no_res;\n", "after"),
    ("amdgpu_vm.c", "bc250_no_res", "\tparams.pages_addr = pages_addr;\n\tparams.unlocked = unlocked;\n",
     "\tparams.bc250_no_res = !res;\n", "after first line"),
    ("amdgpu_vm_pt.c", "static int bc250_sysmem_frag_scope", "module_param(bc250_sysfrag_capped, int, 0444);\n",
     "static int bc250_sysmem_frag_scope = 1;\n"
     "module_param(bc250_sysmem_frag_scope, int, 0644);\n"
     "MODULE_PARM_DESC(bc250_sysmem_frag_scope, \"BC-250: which system-memory updates the cap applies to "
     "(1 = only those without a TTM resource, i.e. KFD SVM; 0 = all)\");\n", "after"),
    ("amdgpu_vm_pt.c", "params->bc250_no_res", cond,
     "\t    (!READ_ONCE(bc250_sysmem_frag_scope) || params->bc250_no_res) &&\n", "after"),
]
done = 0
for name, marker, anchor, text, where in steps:
    s = new[name]
    if marker in s:
        continue
    if s.count(anchor) != 1:
        sys.exit("anchor found %d times in %s: %r\nport by hand; nothing was written" % (s.count(anchor), name, anchor[:70]))
    if where == "before":
        text = text + anchor
    elif where == "after":
        text = anchor + text
    else:  # after first line
        first = anchor.index("\n") + 1
        text = anchor[:first] + text + anchor[first:]
    new[name] = s.replace(anchor, text, 1)
    done += 1
if not done:
    print("already applied")
    sys.exit(0)
for k, f in files.items():
    if new[k] != src[k]:
        open(f, "w", newline="").write(new[k])
print("applied (%d of %d steps; the rest were already there)" % (done, len(steps)) if done < len(steps) else "applied")
