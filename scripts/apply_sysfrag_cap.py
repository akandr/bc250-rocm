#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (c) 2026 VoodooMods LLC
# Assisted-by: Claude (Anthropic)
"""Add the bc250_sysmem_frag_max module parameter to amdgpu_vm_pt.c of a kernel tree.

On the BC-250, host-to-device copies of pageable memory can arrive silently wrong, with no fault and no kernel
message (logs/sysfrag-2026-11-26/). SVM maps physically contiguous host pages with fragment PTEs (one PTE that
claims a 2^n-page block). When part of such a block is unmapped and remapped, only that part's PTEs are rewritten;
the other PTEs of the block keep their old fragment field, so a page-table walk through any of them builds the
whole-block translation and sends the remapped pages to their old frames. A TLB flush cannot help, because the
translation is rebuilt from the page table. With no fragment on system-memory PTEs, no PTE claims a block.

This caps the fragment that amdgpu_vm_pte_fragment() picks for PTEs with AMDGPU_PTE_SYSTEM on PCI device 0x13FE.
Default -1 = stock behaviour, so amdgpu.bc250_sysmem_frag_max=0 on the kernel command line turns it on (every
system-memory PTE a plain 4 KiB entry) and the stock behaviour stays one boot argument away. VRAM mappings are not
touched. The parameter is 0644 so an A/B can switch it on a running system (scripts/sysfrag_ab.sh); a new value
applies to mappings made after it. Read-only counter bc250_sysfrag_capped: fragment decisions the cap changed
(it counts only mappings without a pages_addr array, so it undercounts; it is a liveness check, not a total).
Idempotent; refuses to run if an anchor has moved.

Usage: apply_sysfrag_cap.py <kernel tree>
"""
import os
import sys

if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
    sys.exit("usage: apply_sysfrag_cap.py <kernel tree>")
p = os.path.join(sys.argv[1], "drivers/gpu/drm/amd/amdgpu/amdgpu_vm_pt.c")
if not os.path.exists(p):
    sys.exit("not a kernel tree: %s has no drivers/gpu/drm/amd/amdgpu/amdgpu_vm_pt.c" % sys.argv[1])
s = open(p).read()
if "bc250_sysmem_frag_max" in s:
    print("already applied")
    sys.exit(0)

decl_anchor = "static void amdgpu_vm_pte_fragment(struct amdgpu_vm_update_params *params,\n"
decl = ("/* BC-250: cap the fragment of system-memory PTEs (-1 = stock). */\n"
        "static int bc250_sysmem_frag_max = -1;\n"
        "module_param(bc250_sysmem_frag_max, int, 0644);\n"
        "MODULE_PARM_DESC(bc250_sysmem_frag_max, \"BC-250: cap the PTE fragment of system-memory mappings "
        "(-1 = stock, 0 = 4 KiB entries only)\");\n"
        "static int bc250_sysfrag_capped;\n"
        "module_param(bc250_sysfrag_capped, int, 0444);\n\n")
cap_anchor = ("\tif (params->adev->asic_type < CHIP_VEGA10)\n"
              "\t\tmax_frag = params->adev->vm_manager.fragment_size;\n"
              "\telse\n"
              "\t\tmax_frag = 31;\n")
cap = ("\n"
       "\tif (READ_ONCE(bc250_sysmem_frag_max) >= 0 && (flags & AMDGPU_PTE_SYSTEM) &&\n"
       "\t    params->adev->pdev && params->adev->pdev->device == 0x13FE &&\n"
       "\t    max_frag > (unsigned int)READ_ONCE(bc250_sysmem_frag_max)) {\n"
       "\t\tunsigned int frag_cap = READ_ONCE(bc250_sysmem_frag_max);\n"
       "\t\tunsigned int want = min_t(unsigned int, ffs(start) - 1, fls64(end - start) - 1);\n"
       "\n"
       "\t\tif (!params->pages_addr && want > frag_cap)\n"
       "\t\t\tbc250_sysfrag_capped++;\n"
       "\t\tmax_frag = frag_cap;\n"
       "\t}\n")
for a in (decl_anchor, cap_anchor):
    if s.count(a) != 1:
        sys.exit("anchor found %d times in amdgpu_vm_pt.c: %r\nport by hand" % (s.count(a), a[:70]))
s = s.replace(decl_anchor, decl + decl_anchor, 1)
s = s.replace(cap_anchor, cap_anchor + cap, 1)
open(p, "w").write(s)
print("applied")
