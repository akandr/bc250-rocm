#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (c) 2026 VoodooMods LLC
# Assisted-by: Claude (Anthropic)
"""DIAGNOSTIC ONLY, NOT A FIX: do not build this into a module you rely on. The workaround is
apply_sysfrag_cap.py with amdgpu.bc250_sysmem_frag_max=0.

Adds the bc250_sysmem_refrag module parameter to amdgpu_vm_pt.c (independent of apply_sysfrag_cap.py). It exists to
test one hypothesis, and it did (logs/sysfrag-2026-11-26/refrag-diagnostic/): with it on, the wrong batches went
from 116 of 1040 to 0. It is unsafe as a fix: the read-modify-write below is not atomic against a concurrent update
of the same page table, and fragment blocks wider than one page table (> 2 MiB) are not reached.

Hypothesis (logs/sysfrag-2026-11-26/pte-trace/neighbor-frag.txt, from scripts/neighbor_frag.py): a partial clear or remap inside a system-memory
fragment block leaves the untouched PTEs of that block with their old fragment field, so a walk through any of them
builds a big translation that sends the changed pages to their old frames. No TLB flush helps, because the
translation is rebuilt from the page table.

Change: after amdgpu_vm_ptes_update() writes a run of leaf PTEs that are system memory or invalid, every other PTE
in the same page table whose fragment block overlaps the run (and is itself system memory or invalid) is rewritten
with its fragment field cleared. Address and flags are kept, so this never maps or unmaps anything; frag 0 is always
a correct encoding. CPU page-table updates only (the KFD compute VM on a full-visible-VRAM board); other updates are
counted and skipped. Blocks larger than one page table (fragment > 9) are counted, not handled.

0x13FE only, parameter 0644, default 0 (off). Counters (0444): bc250_refrag_calls, bc250_refrag_cleared,
bc250_refrag_skipped (non-CPU update or no kernel mapping), bc250_refrag_wide (a fragment wider than the page table).
Known gap for an experiment: the read-modify-write of a neighbour is not atomic against a concurrent update of the
same page table from another path.

Usage: apply_neighbour_refrag.py <kernel tree>. Idempotent; refuses if an anchor moved.
"""
import os
import sys

if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
    sys.exit("usage: apply_neighbour_refrag.py <kernel tree>")
p = os.path.join(sys.argv[1], "drivers/gpu/drm/amd/amdgpu/amdgpu_vm_pt.c")
src = open(p).read()
if "bc250_sysmem_refrag" in src:
    print("already applied")
    sys.exit(0)

A1 = "/**\n * amdgpu_vm_ptes_update - make sure that page tables are valid\n"
A2 = ("\t\t\tamdgpu_vm_pte_update_flags(params, to_amdgpu_bo_vm(pt),\n"
      "\t\t\t\t\t\t   cursor.level, pe_start, dst,\n"
      "\t\t\t\t\t\t   nptes, incr, upd_flags);\n")
for name, a in (("ptes_update doc comment", A1), ("pte_update_flags call", A2)):
    if src.count(a) != 1:
        sys.exit("anchor '%s' found %d times; port by hand" % (name, src.count(a)))
if "amdgpu_vm_pt_num_entries(" not in src.split(A1)[0]:
    sys.exit("amdgpu_vm_pt_num_entries not defined before amdgpu_vm_ptes_update; port by hand")

HELPER = r'''static int bc250_sysmem_refrag;
module_param(bc250_sysmem_refrag, int, 0644);
MODULE_PARM_DESC(bc250_sysmem_refrag, "BC-250 experiment: after a system-memory or clearing PTE write, clear the fragment field of other PTEs whose fragment block overlaps it (0 = off)");
static int bc250_refrag_calls;
module_param(bc250_refrag_calls, int, 0444);
static int bc250_refrag_cleared;
module_param(bc250_refrag_cleared, int, 0444);
static int bc250_refrag_skipped;
module_param(bc250_refrag_skipped, int, 0444);
static int bc250_refrag_wide;
module_param(bc250_refrag_wide, int, 0444);

static void bc250_refrag_neighbours(struct amdgpu_vm_update_params *params,
				    struct amdgpu_bo *pt, unsigned int level,
				    unsigned int idx, unsigned int nptes,
				    uint64_t flags)
{
	struct amdgpu_device *adev = params->adev;
	u8 __iomem *base;
	unsigned int n, j;

	if (!READ_ONCE(bc250_sysmem_refrag) || level != AMDGPU_VM_PTB ||
	    !adev->pdev || adev->pdev->device != 0x13FE)
		return;
	if ((flags & AMDGPU_PTE_VALID) && !(flags & AMDGPU_PTE_SYSTEM))
		return;
	if (!params->vm->use_cpu_for_update || !amdgpu_bo_kptr(pt)) {
		bc250_refrag_skipped++;
		return;
	}
	n = amdgpu_vm_pt_num_entries(adev, level);
	if (idx >= n)
		return;
	nptes = min(nptes, n - idx);
	bc250_refrag_calls++;
	base = (u8 __iomem *)amdgpu_bo_kptr(pt);
	for (j = 0; j < n; j++) {
		unsigned long long lo, hi;
		unsigned int f;
		u64 pte;

		if (j >= idx && j < idx + nptes)
			continue;
		pte = readq(base + j * 8);
		f = (pte >> 7) & 0x1f;
		if (!f)
			continue;
		if ((pte & AMDGPU_PTE_VALID) && !(pte & AMDGPU_PTE_SYSTEM))
			continue;
		if ((1ULL << f) >= n) {
			if ((1ULL << f) > n)
				bc250_refrag_wide++;
			lo = 0;
			hi = n;
		} else {
			lo = j & ~((1U << f) - 1);
			hi = lo + (1U << f);
		}
		if (lo < idx + nptes && idx < hi) {
			writeq(pte & ~AMDGPU_PTE_FRAG(0x1fULL), base + j * 8);
			bc250_refrag_cleared++;
		}
	}
}

'''

HOOK = ("\t\t\tbc250_refrag_neighbours(params, pt, cursor.level,\n"
        "\t\t\t\t\t\tpe_start / 8, nptes, upd_flags);\n")

src = src.replace(A1, HELPER + A1, 1).replace(A2, A2 + HOOK, 1)
open(p, "w").write(src)
print("applied")
