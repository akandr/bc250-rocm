# Silent wrong data on pageable copies, both ways: stale fragment PTEs after a partial SVM unmap, 2026-11-26

Module: this repository's production tree (40-CU unlock, `bc250_flush_pasid_kiq`, runlist flush on unmap and
map) plus [`scripts/apply_sysfrag_cap.py`](../../scripts/apply_sysfrag_cap.py). Kernel 7.3.4-200.fc44, Fedora 44,
`amdgpu.bc250_cc_write_mode=3 amdgpu.disable_cu=1.1.3 amdgpu.bc250_flush_pasid_kiq=0
amdgpu.bc250_flush_by_runlist=3 ttm.pages_limit=4194304 amdgpu.gpu_recovery=0`, navi12 SDMA firmware, ROCm 7.1
userspace built for gfx1013, PyTorch 2.9.1 from source. A different board from the one the rest of this repository
measures (1002:13FE, 38 CU, sclk held at 1500 MHz). The module also carried a separate experiment parameter,
`bc250_mmio_type0`, left at 0 throughout; it is not part of this change. Every arm is a runtime value of
`amdgpu.bc250_sysmem_frag_max` (or, in [`refrag-diagnostic/`](refrag-diagnostic/), of `amdgpu.bc250_sysmem_refrag`);
nothing else differs between arms.

## What was wrong

An inference loop that builds a fresh float32 host array per batch (up to 1024 x 1 x 64 x 100 = 26 MB) and copies
it with `torch.tensor(b, device="cuda")` received wrong input on the GPU for some batches, with no fault and no
kernel message, on the production settings. Comparing an exact checksum of each batch on the GPU with the host
array's caught it in 11 of 12 processes. Training losses looked normal and the allocation-reuse checks in this
repository passed, so nothing showed until outputs were compared byte for byte.

The same stale translation misdirects copies the other way too (found 2026-12-04, [below](#device-to-host-copies-2026-12-04)):
a device-to-host copy into pageable memory writes part of its data to old frames, so the destination keeps stale
bytes on those pages and the data lands in other memory of the process, including another live allocation. In glibc's
heap that is memory corruption, which is what the one `corrupted double-linked list` abort in the scope test was
most likely hit by.

## Why

HIP locks pageable host ranges of about 1 MiB and up for a direct copy; on this kernel that is an SVM range
registration, and SVM writes **fragment** PTEs wherever the host pages happen to be physically contiguous: one PTE
field that tells the GPU the whole aligned 2^n-page block is one contiguous run. When glibc gives heap memory back
and faults it in again, a host page moves to a new frame, and the MMU notifier makes SVM unmap just the pages that
changed. `svm_range_unmap_from_gpu()` clears only `[start, last]`; the other PTEs of the block are never rewritten
and keep their old fragment field. A page-table walk through any of those neighbours builds the whole-block
translation, which sends the remapped pages back to their old frames. No TLB flush can help, because that
translation is rebuilt from the page table after the flush. The translation serves writes as well as reads: a
device-to-host copy through a stale neighbour writes the page's data to its old frame, which by then may belong to
other memory.

[`pte-trace/timeline.txt`](pte-trace/timeline.txt) is one caught batch, from ftrace (tracepoint
`amdgpu_vm_update_ptes` with stacks, markers around every copy), for the first wrong page:

1. batch 23: SVM maps 0x55b558200-0x55b55827f as one **fragment 7** block (128 pages, 512 KiB, flags 0x3e7);
2. batch 25: the MMU notifier fires (`svm_range_cpu_invalidate_pagetables`) and only 0x55b558228-0x55b55822f
   (8 pages) are cleared (flags 0x180), then `svm_range_unmap_from_gpus` flushes with the runlist rebuild;
3. batch 29: SVM maps the page again with its new frame as a plain 4 KiB PTE (flags 0x67), flush;
4. the copy for batch 29 delivers batch 23's bytes for that page. At batch 29, 40 PTEs of the batch-23 block still
   carry fragment 7.

[`scripts/neighbor_frag.py`](../../scripts/neighbor_frag.py) checks this against the whole trace
([`pte-trace/neighbor-frag.txt`](pte-trace/neighbor-frag.txt) is its output, and it reproduces byte for byte):

- for each of the 8 sampled wrong chunks of batch 29, the frame a stale neighbour implies for the page (its frame
  plus the offset) equals that page's frame at batch 23, the batch whose bytes arrived: 8 of 8;
- all 51 pages of the wrong span lie under such a stale fragment. 29 other pages of the copy are covered too and
  arrived right, so a stale fragment allows the wrong read but doesn't force it; it depends on which PTE the walk
  reads first.

Every system-memory map in [`pte-trace/frag-stacks.txt.xz`](pte-trace/frag-stacks.txt.xz) goes
`svm_range_set_attr -> svm_range_validate_and_map -> svm_range_map_to_gpus -> amdgpu_vm_update_range ->
amdgpu_vm_ptes_update`, with fragments 1 to 7. Consistent with the above, the runlist rebuild did not help, and
neither did a type-0 MMIO invalidation of every KFD VMID on every hub (acknowledged, thousands per process). Copies
by blit kernels (`HSA_ENABLE_SDMA=0`) arrive wrong too. The code involved is generic KFD SVM, not BC-250 specific;
whether other GPUs hit it is not tested.

An earlier reading of the same trace, in the first post of [akandr/bc250-rocm#2](https://github.com/akandr/bc250-rocm/issues/2),
blamed a TLB entry that survives the flush. The neighbour check and the intervention below replace it.

## The change and what it does

`amdgpu.bc250_sysmem_frag_max` caps the fragment `amdgpu_vm_pte_fragment()` picks for PTEs with `AMDGPU_PTE_SYSTEM`
on 0x13FE; -1 (default) is stock, 0 makes every system-memory PTE a 4 KiB entry, so no system-memory PTE claims a
block. VRAM mappings are not touched. [`apply_sysfrag_cap.diff`](apply_sysfrag_cap.diff) is the change as applied to
the 7.3.4 tree.

**The shipped check** ([`check-ab/`](check-ab/), [`scripts/sysfrag_ab.sh`](../../scripts/sysfrag_ab.sh) running
[`scripts/sysfrag_check.py`](../../scripts/sysfrag_check.py): synthetic seeded data shaped like the loop above, 130
batches a process, a warm-up first, order alternating within pairs):

| `bc250_sysmem_frag_max` | processes with a wrong batch | wrong batches |
|---|---|---|
| -1 | 7 of 8 | 86 of 1040 |
| 0 | 0 of 8 | 0 of 1040 |

No kernel lines during the run. Median time 8.0 s against 6.5 s, but the stock arm's time includes reading back
and describing its wrong batches, so it is not a speed comparison. With this synthetic data the wrong words did not
equal any of the eight batches before at the same offsets: the old frame held something else by then.

**The loop that found it** ([`real-loop/`](real-loop/); a small CNN over 24 spectrogram files, the workload and
data are not included; arms interleaved, one process per trial):

| probe | -1 | cap |
|---|---|---|
| exact checksum of each batch on arrival, 5 passes, cap 0 | 11 of 12 processes wrong (1-18 batches each) | 0 of 12 |
| same, cap 1 | 4 of 8 | 0 of 8 |
| same, cap 2 | 8 of 8 | 1 of 8 (one batch) |
| same, cap 4 | 8 of 8 | 7 of 8 |
| same, cap 6 | 6 of 8 | 6 of 8 |
| first convolution, GPU against CPU, 5 passes, cap 0 | 5 of 6 wrong | 0 of 6 |
| 12 repeated inference passes bit-identical, cap 0 | 4 of 6 differ | 0 of 6 |

So 4 and 8 KiB entries are clean on this test, 16 KiB lets one batch through, 64 KiB and up barely help. With cap 0
only: a 300 s map/unmap churn (912 rounds, 39 GB, every byte checked) and four alias-check seeds were clean.
Speed at cap 0: the arrival check 8.6-8.9 s in both arms, first-convolution 80 s in both, repeated inference 16.6
against 16.9 s. A 6,000-step training run per arm gave byte-identical saved weights (sha256 d6804946...); train
time 210.2 s capped against 202.4 s stock, one pair, so +3.8 % may be noise.

**Without a kernel change**, `GPU_PINNED_MIN_XFER_SIZE=4194304` stops HIP locking pageable memory and copies through
its own staging buffer: 0 of 4 and 0 of 6 processes wrong on the arrival and first-convolution checks, 3 to 9
percent slower on these copy-bound loops. It covers only HIP's own copies, not other SVM users.

## The intervention (diagnostic, not a fix)

[`refrag-diagnostic/`](refrag-diagnostic/) tests the mechanism directly.
[`scripts/apply_neighbour_refrag.py`](../../scripts/apply_neighbour_refrag.py) adds `amdgpu.bc250_sysmem_refrag`
(0644, default 0): after a system-memory or clearing PTE write, it rewrites the other PTEs of that page table whose
fragment block overlaps the write, with their fragment field cleared. Addresses and flags stay the same, nothing new
is flushed, and the cap stays at -1 in both arms. [`refrag-diagnostic/refrag-applied.diff`](refrag-diagnostic/refrag-applied.diff)
is the change as built. Same synthetic check, one boot, 8 pairs, order alternating
([`scripts/refrag_ab.sh`](../../scripts/refrag_ab.sh), output in [`refrag-diagnostic/ab1/`](refrag-diagnostic/ab1/)):

| `bc250_sysmem_refrag` | processes with a wrong batch | wrong batches |
|---|---|---|
| 0 | 7 of 8 | 116 of 1040 |
| 1 | 0 of 8 | 0 of 1040 |

With it on, 3,480 to 8,247 neighbour PTEs per process had their fragment cleared. The change only touches the
neighbours' fragment fields, so those stale fields are enough to cause every wrong batch. One kernel line during
the run, `clocksource: Watchdog remote CPU 3 read timed out`, which is timekeeping, not amdgpu.

**Do not use it as a fix.** Some fragments here are larger than one page table (> 2 MiB, counted as `wide`: 178 to
2,924 per process), and it doesn't reach the other tables such a block spans. Its read-modify-write isn't atomic
against a concurrent update of the same page table. It only covers CPU page-table updates. A real fix belongs where
the range is known, in the KFD SVM partial unmap/remap: re-fragment what's left of the block so no fragment spans
the hole. Until then the cap is a correct workaround, at the cost of 4 KiB entries for host memory.

## Validation of the scripts as shipped, 2026-12-02

[`validation-2026-12-02/`](validation-2026-12-02/), same board, the five scripts identical to `scripts/` apart from a copyright comment line removed afterwards.

**Build.** A fresh tree from `kernel-7.3.4-200.fc44.src.rpm` with step 1 of this repository's README (its
`main` at 25a8d2a, duggasco's patch at ae7c30c), then `apply_sysfrag_cap.py`, then `apply_neighbour_refrag.py`
on top ([`validate-build.sh`](validation-2026-12-02/validate-build.sh), [`build-b.sh`](validation-2026-12-02/build-b.sh),
output in `build.out` and `buildb.out`). Each script applied, said `already applied` on a second run, and
`apply_sysfrag_cap.py` refused a copy with a moved anchor (exit 1, file untouched). Both builds: 0 warnings, the new
parameters in `modinfo`. The freshly built `amdgpu_vm_pt.o` (cap + refrag) has the same `.text`, `.rodata`, `.data`
and relocations (126 of 126: offset, type, symbol, addend) as the module behind every result above; the source
differs only in a comment, the parameter description and one variable name
([`vm_pt.c.running-vs-fresh.diff`](validation-2026-12-02/vm_pt.c.running-vs-fresh.diff), `run.out`).

**The check needs a recent boot.** On the board as it was found, up 5 days with the cap on its command line, the
stock arm came back clean, so the A/Bs were repeated until the difference was clear:

| board state | `sysfrag_ab.sh`, -1 | 0 | `refrag_ab.sh`, 0 | 1 |
|---|---|---|---|---|
| up 5 days, another GPU process running ([`check-ab/`](validation-2026-12-02/check-ab/), [`refrag-ab/`](validation-2026-12-02/refrag-ab/)) | 0 of 8, 0 of 1040 | 0 of 8 | 0 of 8, 0 of 1040 | 0 of 8 |
| same, 20 passes a process ([`check-long/`](validation-2026-12-02/check-long/)) | 0 of 3, 0 of 1560 | 0 of 3 | | |
| same, the other GPU process stopped ([`check-ab-nosight/`](validation-2026-12-02/check-ab-nosight/), [`refrag-ab-nosight/`](validation-2026-12-02/refrag-ab-nosight/)) | 0 of 8, 0 of 1040 | 0 of 8 | 0 of 8, 0 of 1040 | 0 of 8 |
| rebooted without the cap argument, run at once ([`check-ab-freshboot/`](validation-2026-12-02/check-ab-freshboot/), [`refrag-ab-freshboot/`](validation-2026-12-02/refrag-ab-freshboot/)) | **6 of 8, 116 of 1040** | 0 of 8 | **8 of 8, 153 of 1040** | 0 of 8 |
| rebooted with `amdgpu.bc250_sysmem_frag_max=0`, run at once ([`check-ab-capboot/`](validation-2026-12-02/check-ab-capboot/)) | **7 of 8, 123 of 1040** | 0 of 8 | | |

So the boot argument does not hide it and a second GPU process does not; something that builds up over days of
uptime does. In the long-uptime runs the cap still changed 14k-31k fragment decisions a process and the refrag still
cleared stale neighbours, so fragments and partial unmaps still happened; they just stopped producing wrong reads.
Why is not known. Run `sysfrag_ab.sh` soon after a boot: a clean stock arm on a board that has been up for days does
not show the board is unaffected. No kernel lines during any run; GPU 48-52 °C.

## The cap scoped to SVM, 2026-12-04

On akandr's board (kernel 7.2.5, 40 CU, 1500 MHz), right after a boot, `sysfrag_ab.sh` gave stock 6 of 8
processes / 106 of 1040 batches wrong and cap 0 of 8: it reproduces on a second board and kernel. But there the model
weights live in GTT, so the cap hit them too (llama-bench, `-fa` on, 3 interleaved passes, output and PPL identical
in both arms):

| model | pp512 stock → cap | tg128 stock → cap |
|---|---|---|
| qwen2.5-1.5B Q4_K_M | 1780 → 1449 | 184 → 176 |
| qwen3-8B Q8_0 | 415 → 211 | 38.7 → 34.6 |
| qwen3.6-35B-A3B | 595 → 548 | 72.2 → 66.8 |

His `bc250_sysmem_frag_scope` ([`apply_sysfrag_scope.py`](scope-2026-12-04/apply_sysfrag_scope.py), as posted)
applies the cap only to updates made without a TTM resource (`params.bc250_no_res = !res` in
`amdgpu_vm_update_range()`). In 7.3.4 that is the KFD SVM map and unmap (`kfd_svm.c`, both pass `res = NULL`), the
clearing of freed or PRT ranges (no `AMDGPU_PTE_SYSTEM`) and the single-page fault redirect (no fragment). Buffer
objects (GTT, userptr) keep stock fragments. That matches the mechanism, not only the benchmark: when a BO mapping is
split, `amdgpu_vm_bo_clear_mappings()` puts the pieces left on either side back on the invalid list and they are
rewritten within their own bounds, which is the re-fragmenting the SVM partial unmap lacks. On his board: 6 of 8 → 0
of 8 wrong, llama-bench within 0.5 % of stock on all three models.

**On this board** ([`scope-2026-12-04/`](scope-2026-12-04/)): his script on top of the cap, built from the fresh tree
of the validation above (module C, 0 warnings, [`apply_sysfrag_scope.diff`](scope-2026-12-04/apply_sysfrag_scope.diff)),
booted, and the test started 25 s after boot. Three arms, order rotating per round: stock (`frag_max=-1`), the global
cap (`frag_max=0`, `scope=0`) and the scoped cap (`frag_max=0`, `scope=1`)
([`scope_ab.sh`](scope-2026-12-04/scope_ab.sh), output in [`ab/`](scope-2026-12-04/ab/)):

| probe | stock | global cap | scoped cap |
|---|---|---|---|
| `sysfrag_check.py`, 8 rounds | 5 of 8 processes, 70 of 1040 batches wrong | 0 of 8 | 0 of 8 |
| the original loop, exact checksum of each batch on arrival, 8 rounds | 6 of 7 processes wrong (81 wrong batch reads); the 8th aborted, below | 0 of 8 | 0 of 8 |
| first convolution, GPU against CPU, 4 rounds | 4 of 4 wrong | 0 of 4 | 0 of 4 |
| 12 repeated inference passes bit-identical, 4 rounds | 4 of 4 differ | 0 of 4 | 0 of 4 |
| a 6,000-step training run | saved weights sha256 d6804946... | (26 Nov: d6804946...) | d6804946... |

Fragment decisions the cap changed per process (median, `bc250_sysfrag_capped`, which counts only mappings without a
`pages_addr` array): synthetic check 10,988 global against 3,082 scoped, arrival check 10,239 against 1,960, the
convolution and inference checks 409,731 against 400,026. So these processes also have buffer-object mappings the
global cap changed and the scoped one leaves alone, and none of those produced a wrong batch. Speed: the scoped and
the global cap cost the same on these loops (median per process 6.3 and 6.5 s synthetic, 8.4 and 8.6 s arrival,
80.0 s convolution in all three arms, 16.8 and 16.9 s inference against 16.5 s stock; train time 208.1 s scoped
against 202.4 s stock, one pair, as on 26 Nov). Their host memory reaches the GPU through SVM, which the scoped cap
still covers; the gain is for workloads whose host memory is in buffer objects, as on akandr's board.

One stock-arm process of the arrival check aborted with glibc's `corrupted double-linked list` before it wrote its
result, so that arm has 7 results. No capped process aborted and the kernel logged nothing then. The device-to-host
test below is the likely cause: misdirected GPU writes into the process's heap. That abort itself was not traced. The one kernel line during the run is `clocksource: Watchdog remote CPU 11 read timed out` (timekeeping).

**As shipped.** [`scripts/apply_sysfrag_cap.py`](../../scripts/apply_sysfrag_cap.py) now adds both parameters, with
`bc250_sysmem_frag_scope` defaulting to 1, so the boot arguments stay `amdgpu.bc250_sysmem_frag_max=0` and `=0` on
the scope brings back the global cap. A tree patched by its first version gets only the scope added. On this board it gave
identical files from the README-only sources and from a tree with the first cap, 0 warnings (module D,
[`build-d.out`](scope-2026-12-04/build-d.out), [`apply_sysfrag_cap-final.diff`](scope-2026-12-04/apply_sysfrag_cap-final.diff));
it differs from module C only in the default, the order of the declarations and the comment and description text.
Booted with that module and run at once, `sysfrag_ab.sh` as shipped with the scope at its default
([`check-ab-final/`](scope-2026-12-04/check-ab-final/)):

| `bc250_sysmem_frag_max` (scope 1) | processes with a wrong batch | wrong batches |
|---|---|---|
| -1 | 8 of 8 | 145 of 1040 |
| 0 | 0 of 8 | 0 of 1040 |

No kernel lines during the run.

## Device-to-host copies, 2026-12-04

The `corrupted double-linked list` abort above came from a stock-arm process with no kernel message, which is what a
GPU write into the process's own heap would look like. [`scripts/sysfrag_d2h_check.py`](../../scripts/sysfrag_d2h_check.py)
looks for such writes. It runs the host-to-device loop of `sysfrag_check.py`, and after each batch copies a GPU tensor
the size of the batch into a fresh pageable host array (`torch.from_numpy(dst).copy_(g)`). Every int64 word of that
tensor names its copy and its word index, so a word found anywhere says where it was meant to go. A 64 MB pool of
canary arrays, part of it freed and reallocated after every batch, is checked after every copy. `PLANT=1` checks the
detector itself: it plants 8 words of an earlier copy in a canary and 2 missing words in a destination, and the result
reports exactly those ([`plant.json`](d2h-2026-12-04/shipped/plant.json)).

Same board and module D, booted with `amdgpu.bc250_sysmem_frag_max=0` (the stock arm sets -1), all on one boot, the
runs starting 0.5 to 41 minutes after it. Arms alternate within pairs, one process a trial, a warm-up first:

| run | stock: processes with any wrong copy | stock: device-to-host copies wrong | stock: canary hits | cap 0 |
|---|---|---|---|---|
| round 1, the first version of the check ([`exploratory/`](d2h-2026-12-04/exploratory/)), 8 pairs | 4 of 8 | 3, in 3 processes | 0 | 0 of 8 |
| round 2, 512 MB of canaries, 4 pairs | 2 of 4 (host-to-device only) | 0 | 0 | 0 of 4 |
| round 3, 8 pairs | 4 of 8 | 18, in 4 processes | 4, in 1 process: 3,200 words of the copy just made | 0 of 8 |
| `sysfrag_ab.sh` with `CHECK=scripts/sysfrag_d2h_check.py`, page fields by array index ([`ab-d2h-first-fields/`](d2h-2026-12-04/shipped/ab-d2h-first-fields/)) | 4 of 8, 17 of 1040 batches | 9, in 3 processes | 1, in 1 process: 4,608 words of the copy just made | 0 of 8 |
| the same, as shipped (page fields by address, [`ab-d2h/`](d2h-2026-12-04/shipped/ab-d2h/)) | 4 of 8, 17 of 1040 batches | 5, in 2 processes | 0 | 0 of 8 |

Over the five runs: a wrong device-to-host copy in 12 of 36 stock processes, a canary hit in 2, and nothing wrong in
any of the 36 capped processes. No process died and the kernel logged nothing. The host-to-device check as shipped ran
on the same boot ([`ab-h2d/`](d2h-2026-12-04/shipped/ab-h2d/)): 7 of 8 processes / 120 of 1040 batches wrong stock, 0
of 8 capped. A btrfs scrub after the runs found no errors.

What a wrong device-to-host copy looks like, in every event logged:

- part of the destination is not written: wrong words on 6 to 162 of its pages per wrong copy. What is there instead is
  never zeros or canary words but float32 values in the batches' range: old host-to-device batch data. The destinations
  are in glibc's heap (the arrays start 368, 512, 1088 or 3024 bytes into their first page, not at 16 as in a mapping of
  their own), on memory that held earlier batches;
- the missing pages' data turns up on other pages of the same destination, up to about 42 pages away, and always from the copy
  just made. As measured by address in the shipped run, every such word sits at the offset within its page where it was
  meant to go (512 of 512 and 1,024 of 1,024 words). Some missing pages' data was found nowhere this process watches;
- in two processes the data landed in a canary: a separate, live allocation.

So the stale whole-block translation misdirects the GPU's writes page by page, keeping the offset within the page, to
the frames the remapped pages had before. By then those frames back other memory of the process: the kernel handed
them out again as glibc's heap was faulted back in. A
device-to-host copy into pageable memory on a stock module can therefore overwrite unrelated heap data, and nothing
keeps it off malloc's own chunk headers, which is how a `corrupted double-linked list` abort would follow. Earlier versions
of these fields counted pages by array index. Arrays in the heap don't start on a page boundary, so those runs' in-page
comparisons for canaries mean nothing ([`ab-d2h-first-fields/`](d2h-2026-12-04/shipped/ab-d2h-first-fields/), rounds
1-3). Their counts of missing words, copies and canary hits are unaffected.

## What this does not show

Two boards, two kernels (7.3.4 here, 7.2.5 on akandr's). Why the wrong reads stop after days of uptime is not known.
Whether other gfx10.1 parts, or other GPUs whose pageable copies go through SVM with fragment PTEs, do the same is not
known. The proper fix described above is not built or tested. The cost is measured on copy-bound loops only, not on
workloads that map large host ranges for long. The scoped cap leaves buffer-object mappings at stock fragments; the
reasoning above says they don't leave stale fragments, and no wrong batch came from them here, but no test targets a
split BO mapping (graphics userspace replacing part of a mapping, sparse binding) directly. llama-bench was measured
on akandr's board only. The device-to-host test watches only its own process's memory. A misdirected write could
also land on a frame that has gone back to the kernel or to another process; whether it does is not shown, and the
scrubs after the runs only say the filesystem is intact. The test ran on one board, and the abort in the scope test
was not traced to a specific write.

## Files

| file | what it is |
|---|---|
| `apply_sysfrag_cap.diff` | the change, as applied to `amdgpu_vm_pt.c` of 7.3.4 |
| `check-ab/` | `scripts/sysfrag_ab.sh`, N=8: `trials.jsonl` (one line a process), `summary.txt`, the parameters and kernel command line before, kernel lines during (none) |
| `real-loop/frag_ab-<cap>.log`, `frag-<cap>-{off,cap}.jsonl` | the arrival check on the original loop, per cap, with the number of fragment decisions the cap changed per process |
| `real-loop/real_ab.log`, `real-*.jsonl` | first convolution and repeated inference, then churn and alias checks at cap 0 |
| `real-loop/train_ab.log` | one training run per arm |
| `pte-trace/caught-trace.txt.xz` | the ftrace capture of the run that caught a wrong batch |
| `pte-trace/caught.jsonl` | that wrong batch: the host page, its frame now and its frames at earlier copies |
| `pte-trace/frag-stacks.txt.xz` | stacks of every PTE update in a traced run, with the fragment written |
| `pte-trace/timeline.txt` | the history of the first wrong page, from the two files above |
| `pte-trace/neighbor-frag.txt` | `scripts/neighbor_frag.py` on the capture: the stale-neighbour check |
| `refrag-diagnostic/refrag-applied.diff` | the diagnostic change, as built on top of the cap |
| `refrag-diagnostic/ab1/` | `scripts/refrag_ab.sh`, N=8, same layout as `check-ab/`, with the refrag counters per process |
| `validation-2026-12-02/` | the build from a fresh tree and every A/B of the section above; `*.sh` are the drivers that ran them |
| `scope-2026-12-04/apply_sysfrag_scope.py`, `apply_sysfrag_scope.diff`, `build-c.*` | akandr's scope script as posted, the change it made on top of the cap, and the build of module C |
| `scope-2026-12-04/scope_ab.sh`, `ab/` | the three-arm test: `run.log`, one JSON line a process per part (`p1` synthetic, `p2` arrival, `p3` convolution + inference), parameters before, kernel lines during |
| `scope-2026-12-04/build-d.*`, `apply_sysfrag_cap-final.diff`, `check-ab-final/` | the shipped script on both trees, the change it makes, and `sysfrag_ab.sh` as shipped on that module |
| `d2h-2026-12-04/exploratory/` | the first device-to-host check (`d2h_check.py`) and its driver (`d2h_ab.sh`, which records a process that dies), rounds 1-3 (`run.log`, `trials.jsonl`, each trial's stderr events, parameters before, kernel lines during), and its planted self-test |
| `d2h-2026-12-04/shipped/ab-d2h/`, `plant.*`, `run2.*` | `scripts/sysfrag_ab.sh` with `CHECK=scripts/sysfrag_d2h_check.py` and the self-test, both as shipped (same sha256 as this commit); events per trial in `check.err` |
| `d2h-2026-12-04/shipped/ab-d2h-first-fields/`, `ab-h2d/`, `plant-first-fields.*`, `run.*` | the run before the page fields used addresses, and the host-to-device check as shipped. `sysfrag_ab.sh` differed then only in the summary's wording, and `summary.txt` was regenerated with the final one |
| `d2h-2026-12-04/shipped/scrub*.out` | btrfs scrub after each set: no errors |
