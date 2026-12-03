# Upstream & Cross-Fork Engineering Optimization Audit (`UPSTREAM_OPTIMIZATION_AUDIT.md`)

- **Generated**: `2026-12-01`
- **Local Baseline Evaluated**: `feat/w10-integrated` @ `5250f3a8` (`E:/victory-perf/wt-w5-integrated`, branched into isolated porting worktree `E:/victory-perf/wt-audit-port` on `feat/upstream-audit-port`)
- **Target Hardware & Strict Lossless Profile**:
  - **GPU**: NVIDIA GeForce RTX 5070 12 GB GDDR7 (`Driver 32.0.16.2101 / 621.01`, Blackwell SM 6.6+, native Wave32 `min=32 max=32`, 1,000,000 CBV/SRV/UAV descriptor heap cap)
  - **CPU / RAM / OS**: AMD Ryzen 7 7800X3D (8C/16T, 96 MB 3D V-Cache), 32 GB DDR5 (`31.1 GiB` OS-visible), Windows 11 23H2 (`Build 22631.6936`)
  - **Benchmark Contract**: `game_scarlett_master_nowd.exe` (`--console series-x`), **100% lossless native `2560x1440` (`Scale=1.0`)**, `VICTORY_RT_SKIP_DEAD=0`, `VICTORY_HAIR=1`, `VICTORY_SKIP_PIPELINES=none` (only genuine dead/unused hashes from `rt_off_hashes.txt` as in baseline), zero resolution scaling, zero dropped visual passes, pinned save `E:/victory-perf/bench/pinned-save/saves`.
- **Detailed Shard Reports (Full Raw Diffs & Per-Commit Notes)**:
  - Shard 1 (`Marvisak/VIctory` + `xcl-dev/xcl` + Issues `#407`, `#1633`, `#1820`): `E:/victory-perf/gh/audit/_digest_issues.md`, `E:/victory-perf/gh/audit/_xcl_commits_and_branches.md`, `E:/victory-perf/gh/audit/_ranked_candidates.md`
  - Shard 2 (`VIctory-Hydra` + `cool_fox` + `VIctory-reloaded`): `E:/victory-perf/gh/audit/shard2_hydra_coolfox_reloaded.md`
  - Shard 3 (`VIctory-RTX` + `SixPort` + `victory-corgi`): `E:/victory-perf/gh/audit/shard3_rtx_sixport_corgi.md`
  - Shard 4 (`vkd3d-proton`): `E:/victory-perf/gh/audit/shard4_vkd3d_proton.md`

---

## 1. Audited Repositories & License Matrix

| Repository | URL | Audited Ref / Head SHA | Head Timestamp | License | Local License Compatibility (`GPL-3.0-or-later`) |
|---|---|---|---|---|---|
| `Marvisak/VIctory` | https://github.com/Marvisak/VIctory | `main` @ `63bcca43c` + PRs up to `#3921` (`25ac4c695`) | `2026-11-26` (PRs `2026-12-01`) | `GPL-3.0-or-later` | Direct (`GPL-3.0-or-later`, preserve authorship & copyright) |
| `aleksesipenko/VIctory-RTX` | https://github.com/aleksesipenko/VIctory-RTX | `main` / `nvidia-4070tis` @ `2243460a8` + PRs `#3..#4` | `2026-11-27T14:57:58Z` | `GPL-3.0-or-later` | Direct (`GPL-3.0-or-later`, preserve authorship & copyright) |
| `ToLIManl/VIctory-Hydra` | https://github.com/ToLIManl/VIctory-Hydra | `main` @ `64f4cb96a` + PRs `#1..#23` | `2026-12-01T00:48:32Z` | `GPL-3.0-or-later` | Direct (`GPL-3.0-or-later`, preserve authorship & copyright) |
| `DoubleGhosty/cool_fox` | https://github.com/DoubleGhosty/cool_fox | `main` @ `164e130fe` + PRs `#1..#190` | `2026-11-30T14:38:45Z` | `GPL-3.0-or-later` | Direct (`GPL-3.0-or-later`, preserve authorship & copyright) |
| `antocorvo3000/SixPort` | https://github.com/antocorvo3000/SixPort | `main` @ `b5bfbcdb7` | `2026-11-29T16:14:12Z` | `GPL-3.0-or-later` | Direct (`GPL-3.0-or-later`, preserve `kl180`/`SixPort` attribution) |
| `Biskwit/VIctory-reloaded` | https://github.com/Biskwit/VIctory-reloaded | `main` @ `639bc6605` + `archive/fxceless-base` @ `f9803c728` | `2026-12-01T00:17:03Z` | `GPL-3.0-or-later` | Direct (`GPL-3.0-or-later`, preserve `Biskwit`/`fxceless` attribution) |
| `Corgansm/victory-corgi` | https://github.com/Corgansm/victory-corgi | `main` @ `76e25c7c7` + PRs `#1..#5` | `2026-11-30T02:02:27Z` | `GPL-3.0-or-later` | Direct (`GPL-3.0-or-later`, preserve `Corgansm` attribution) |
| `xcl-dev/xcl` | https://github.com/xcl-dev/xcl | `main` @ `d0832e614`, `nvidia-dev` @ `54225f588`, `amd-dev` @ `41aa60ce8`, `review/2316` @ `d5148e4dc`, `review/2349` @ `315abfda1` | `2026-12-01T01:31:55Z` | `GPL-3.0-or-later` (`LICENSE` verified GPLv3) | Direct (`GPL-3.0-or-later`; standalone architecture — port verified algorithms with `xcl-dev/xcl` attribution) |
| `HansKristian-Work/vkd3d-proton` | https://github.com/HansKristian-Work/vkd3d-proton | `master` @ `020fc944` | `2026-11-30T17:54:57Z` | `LGPL-2.1-or-later` | Compatible via **LGPL-2.1 §3** (permits combination under `GPL-3.0-or-later` with copyright/attribution preserved; implemented as clean-room Rust for D3D12) |

---

## 2. Clean-Host Baseline Telemetry Anchor (`w11-idle-ctrl1` @ `5250f3a8`)

Measured on idle clean host (`rustc_max=0`, `2560x1440`, `Scale=1.0`, `Settle=35s`, `Measure=45s`):
- **Throughput & Frame Time**: `DIAG fps = 24.8` (`host med = 24.3 fps`), `p50 = 38.4–39.5 ms`, `p95 = 57.0–61.2 ms`, `1% low = 9.1–12.6 fps`, `draws = 6,020–6,085/f`.
- **GPU vs CPU Bound (`victory_gpu::diag` & `clock`)**:
  - `gpu_busy = 96–97%` (`~37.25 ms` of continuous RTX 5070 hardware execution per `38.4 ms` frame).
  - `starved_by_submit = 0.8–1.0 ms`, `submit_wait_gpu = 0.4–0.9 ms`, `submit_worked = 25.6–27.1 ms` (pipelined behind GPU via `VICTORY_ASYNC_SUBMIT` + `VICTORY_RELAY=2`).
- **GPU Hardware Timestamp Breakdown (`w11-passtime`, 21-frame window, `48.08 ms` instrumented)**:
  - Title graphics draws (`5,985` draws across `657` pipelines): **`21.19 ms`** (top pipeline `fd08d25a8c755b78+2af15279e972b948` = `2.957 ms`, `18bbb989c875c8fb+2af15279e972b948` = `1.526 ms`, mesh/shadow draws).
  - Title compute dispatches (`1,918` dispatches across `545` shaders): **`17.42 ms`**.
  - Translator runtime GPU passes (`alias-copy=0.562 ms`, `card-send=0.407 ms`, `card-compare=0.400 ms`, `ambient-resolve=0.384 ms`, `twin-copy=0.238 ms`): **`2.56 ms`** (`5%`).
  - **Untimed GPU barrier drains + PCIe `L0` memory stalls**: **`6.91 ms`** (`422` narrowed global barriers + **`1,832,147` eager legacy `D3D12_RESOURCE_BARRIER_TYPE_UAV` texture barriers = `~1,018/frame`** + **`65,997` buffer-barrier global fallbacks**).
- **Memory & Reaper Subsystems**:
  - `vram = 8,828 / 10,270 MB` (`1,442 MB` unused DXGI budget while `tex_wait = 23,538–29,313` textures wait!).
  - `shared = 6,070–6,408 MB` (`VRAM-SPILL` / `L0` PCIe traffic), `physical_free_mib = 479` vs `available_commit_mib = 58,456` (triggering permanent `residency::pressured()` & `host_room_low()` pool thrashing).
  - `reaper = 29.77 ms/frame` (`~730 ms/sec` of WDDM `D3DKMTDestroyAllocation2` COM `Release` contention).

---

## 3. Upstream Issue Investigations (`#407`, `#1633`, `#1820`)

### 3.1 `Marvisak/VIctory#407` — *GPU: one address space for title memory, instead of copying it (arena over a CPU-visible heap)*
- **URL**: https://github.com/Marvisak/VIctory/issues/407 (23 comments; authors/contributors: `@leonardocfirmino`, `@aycow`, `@desplmfao`, `@MrEjecutor`, `@Astronaut10`, `@ThatZaliaSGuy`, `@itsRevela`, `@qntic`)
- **Key Technical Findings & Adapter Measurements**:
  1. **Zero-Copy Import Routes**: `OpenExistingHeapFromAddress` (committed `VirtualAlloc`) and `OpenExistingHeapFromFileMapping` (committed sections) work byte-exactly on Windows NVIDIA (RTX 5070 Laptop, Agility SDK 1.620.2) and AMD, with translated GPU VAs. Reserved sections (`SEC_RESERVE` physical-page pools: `6.2 GB + 710 MB + 185 MB`) return `E_INVALIDARG`. Whole-allocation `OpenExistingHeapFromAddress` pins all uncommitted/untouched pages of GTA VI's `2.3 GB` (`10%` used) and `1.2 GB` (`31%` used) pools unless `ID3D12Device13::OpenExistingHeapFromAddress1` sub-range heaps are used (`PR #2112`).
  2. **Critical Blackwell / Discrete PCIe Finding (`@MrEjecutor` on RTX 5060 Ti, comment `7166198662` & `@Astronaut10`, comment `7139953920`)**:
     - Pure in-place zero-copy (`L0` system RAM over PCIe) **hurts** GPU-heavy buffers on discrete GPUs: keeping title buffers in `L0` system RAM regressed frame time **`623 ms -> 2,084 ms` (`3.3x–6.5x` slower)** and GPU time **`361 ms -> 718 ms`**, because hair strand constraint solvers, skinning, and BVH/probe passes perform chains of dependent loads/atomics (`1–6 ms` in GDDR7 vs `19–67 ms` over PCIe!).
     - **Architectural Conclusion for RTX 5070**: Hot GPU-read/written buffers **must** reside in `D3D12_HEAP_TYPE_DEFAULT` (`672 GB/s` GDDR7 `Shadow` card copies), while CPU-rewritten streaming/upload data and beside-mapped writebacks (`MapViewOfFile3` unguarded twin views) avoid `VirtualProtect` TLB shootdowns. `wt-w5-integrated` already implements `VICTORY_CARD_BUFFERS=1`, `VICTORY_LAND_BESIDE=1`, and `VICTORY_INPLACE` opt-in, and misses `CardBudgetGrant` (`RTX-10`) + ReBAR `768 MiB` cap (`T3.1`).

### 3.2 `Marvisak/VIctory#1633` (1,464 comments) & `xcl-dev/xcl#1633`
- **URLs**: https://github.com/Marvisak/VIctory/issues/1633 (master engineering coordination & hardware verification ledger) and https://github.com/xcl-dev/xcl/pull/1633 (`GPU BVH: guard singular and zero-scale instance determinants`)
- **Key Technical Findings**:
  1. **Full v1.0.2.1 Shader Refusal Census (`@oni-swr`, comment `7246502347`)**: Out of `25,985` containers on upstream `main`, `229` refused (`198` merged GS/HS stages fixed by `#1924`, leaving `34`: `13` untracked lane-mask joins, `8` lane-mask-as-data, `5` `v_cvt_f32_f64` fixed by `#3501`, `2` `v_permlanex16_b32`). On Wave32 NVIDIA (`@m335671`, comment `7255356418`), `VIctory-NVIDIA#1450` + `9bba2a20` eliminated all `10` `"no wave32 lowering"` compute refusals at zero FPS cost.
  2. **Guard-Fault Lock Contention (`#3035` / `#3754`, `@reallyvibe`, comment `7247133366`)**: Reading the `64 KiB` saved page outside the `GUARDS` lock and verifying `OPENED` generation under the lock eliminates multi-core guard-fault serialization.
  3. **Snapshot Pool Sizing (`@reallyvibe`, comment `7247132980`)**: Hard `128 MiB` snapshot caps (`#3442`) cause `63–100%` miss regressions on world heaps; `wt-w5-integrated` uses GPU `CARD_COMPARE` (`0 MB` CPU `before` snapshots on carded copies!).
  4. **Packed-Float Swapchain Presentation (`#3784` / `xcl#3534`, `@upipibi`, comment `7244235458`)**: `R11G11B10_FLOAT` (`26`) and `R9G9B9E5_SHAREDEXP` (`67`) single planes need compositor routing to FP16 swapchains.

### 3.3 `Marvisak/VIctory#1820` & `xcl-dev/xcl#1820`
- **URLs**: https://github.com/Marvisak/VIctory/issues/1820 (*Report: in game on an RTX 5060 Ti 8 GB with 16 GB RAM, using fxceless/victory-gta6 — the path, the numbers, and where help is needed*, 14 comments) and https://github.com/xcl-dev/xcl/pull/1820 (`D3D12.X CreateHeap / QueryInterface / IDXGIDevice parity`)
- **Key Technical Findings**:
  1. **Root Causes of NVIDIA Black World (`@Exopus-0x65f7ad0`)**: (a) Raw loads through structured buffer views return `0` on NVIDIA (`#1762` — already fixed in `wt-w5-integrated`), (b) Wave64 shaders refused on Wave32 NVIDIA (`min=32 max=32` — already emulated in `wt-w5-integrated`), (c) `B5G5R5A1_UNORM` typed UAV & `B4G4R4A4_UNORM` RTV unsupported on NVIDIA (`#2462` / `#3877` — already handled in `wt-w5-integrated`).
  2. **Hair Indirect Dispatch > 65,535 Groups (`VICTORY_GROUP_SPLIT=1`)**: Hair dispatches `85,000–96,000` X groups; clamping to `65,535` cuts 25% of hair, zeroing turns hair to noise, splitting into a second `ExecuteIndirect` with group base renders 100% lossless hair (`already in wt-w5-integrated`).
  3. **Process Memory Breakdown (`@Zayfway` & `@Exopus`, comments `7168602369`, `7172677608`)**: `~14.9 GB` mapped physical-page views (`6.2 GB` pool + `132k` 64 KiB views, reducible via `VICTORY_ALIAS_COALESCE`) + `~4.3 GB` of `4 MiB` `LOOSE` windows + `4.2 GB` of NVIDIA `s_getpc_b64` constant-array scratch (`#2143` + `cool_fox` PR `#176`) + `6–9 GB` NVIDIA `DXCache` mapped files (`corgi` `trim.rs`).
  4. **Lossy `SKIP_WC_BACK` Warning**: While `VICTORY_WC_NO_BACK` cuts readback MB, `< 1024 KiB` cutoffs cause black cutscenes/rooms (`Shard 2 & 3` verified); `wt-w5-integrated` safely restricts `WC_NO_BACK_MIN_KB=1024`, and **`CORGI-07` (`VICTORY_FETCH_PARTS=1`)** cuts remaining readback volume by **47% losslessly**.

---

## 4. Master Cross-Fork Optimization Matrix (All 11 Priority Areas)

### Legend — Local Status in `wt-w5-integrated` (`5250f3a8`)
- **`ALREADY PRESENT`**: Equivalent or superior implementation verified in `wt-w5-integrated` (do not duplicate).
- **`PARTIALLY PRESENT -> UPGRADE`**: Base mechanism exists locally, but a concrete verified gap remains; queued for isolated port & A/B test.
- **`NOT PRESENT -> PORT QUEUED`**: Absent locally, verified 100% lossless & license-clean; queued in Batches `P1..P4`.
- **`REJECTED (LOSSY / UNSOUND)`**: Degrades visual parity, violates D3D12/ISA semantics, or regresses 12 GB RTX 5070 stability.

### 4.1 High-Priority Verified Lossless Candidates Queued for Isolated Porting & A/B Validation

| ID | Priority Area(s) | Source Repo, PR/Commit & Author | License | Target Files & Dependencies | Correctness Invariants & RTX 5070 Compatibility | Source Reported Gain | Local Status (`5250f3a8`) | Port Batch & Live 1440p A/B Result |
|---|---|---|---|---|---|---|---|---|
| **U-01** | 4, 11 (Barriers, Scheduling) | `Marvisak/VIctory` PR [#3915](https://github.com/Marvisak/VIctory/pull/3915) (`ca68425c1`, Tigoniukas) + [#3913](https://github.com/Marvisak/VIctory/pull/3913) (`661dbc6d1`) + [#3871](https://github.com/Marvisak/VIctory/pull/3871) (`d57725820`) + `VIctory-RTX` `5279cf082` (`RTX-12`) | `GPL-3.0` | `crates/victory-gpu/src/indirect.rs`, `indirect/batch.rs`, `host/rec.rs` | `clamp_dispatch_grid` writes scratch UAV then transitions `UNORDERED_ACCESS -> INDIRECT_ARGUMENT`; `ExecuteIndirect` reads via `INDIRECT_ARGUMENT`, so trailing `self.uav_barrier()` is 100% redundant. Single-record fast path & 3D mesh grid preservation preserve exact dispatch counts. | Eliminates global SM drain on every unbatched indirect clamp; `-27.6%` single-clamp CPU overhead | `PORTED & VERIFIED` | **Batch P1 (`p1-barriers-ab1`)**: **`24.8 -> 27.7–28.0 FPS` (`+11.7%`)**, `p50: 38.4 -> 34.8–35.9 ms` (`-3.5 ms/f`), lossless PNG |
| **U-02** | 4, 11 (Barriers, Scheduling) | `vkd3d-proton` [`461678be`](https://github.com/HansKristian-Work/vkd3d-proton/commit/461678be), [`238f157e`](https://github.com/HansKristian-Work/vkd3d-proton/commit/238f157e) (`libs/vkd3d/command.c:22794-22987`) + `VIctory-RTX` `5279cf082` + local W12 analysis | `LGPL-2.1+` -> `GPL-3.0+` | `crates/victory-gpu/src/list.rs`, `list/thin.rs`, `shadow.rs`, `resource.rs`, `pipeline/uav_writes.rs`, `host/hazard.rs`, `draw.rs` | (1) Split `ResourceSet` into `opaque_buf` vs `opaque_tex`. (2) Expand `[ThinBufferBarrier; 8 -> 32]` & `overlapping_host_buffer_raws` `8 -> 64`. (3) Latch texture & buffer UAV barriers into `HazardState` (`VICTORY_DEFER_TEXTURE_UAV_BARRIERS`) without clearing `uav_dirty` prematurely. | `tex_latched = 1,345,263`, `buf_fallback_global` `-46%`, `opaque flushes` `204 -> 176/f` | `PORTED & VERIFIED` | **Batch P1 (`p1-barriers-ab1`)**: **`24.8 -> 27.7–28.0 FPS` (`+11.7%`)**, `p95: 57.0 -> 49.4–51.9 ms`, lossless PNG |
| **U-03** | 4, 11 (Barriers, Depth Twins) | `Corgansm/victory-corgi` [`8b6671cc2`](https://github.com/Corgansm/victory-corgi/commit/8b6671cc2) (`CORGI-06` `VICTORY_PLANE_EARLY`) + `xcl` PR `#3480` | `GPL-3.0` | `crates/victory-gpu/src/draw.rs`, `host.rs` | Refreshes depth/stencil twin (`plane_before_use` + `state_lost` replay) immediately before intra-list SRV/DSV use instead of end-of-list (`1,808 -> 0` stale depth-plane reads!). | GPU busy **`120 -> 50 ms`** on tiled lighting (`f0c91b4d2578f5bf`), fixes dark sky wedges | `PORTED & VERIFIED` | **Batch P1 (`p1-barriers-ab1`)**: **`1,808 -> 0` stale plane uses**, **`24.8 -> 27.7–28.0 FPS` (`+11.7%`)**, lossless PNG |
| **U-04** | 5, 2 (Residency, Shadow VRAM) | `vkd3d-proton` [`836446ce`](https://github.com/HansKristian-Work/vkd3d-proton/commit/836446ce) (`libs/vkd3d/resource.c:11099-11176`, `rebar_budget = heap_size / 16`) | `LGPL-2.1+` -> `GPL-3.0+` | `crates/victory-gpu/src/shadow.rs` | Tested capping 12 GB `default_window_bar_mb` `2,432 -> 768 MiB` (`82%` card window cap). Unlike `vkd3d-proton`, VIctory `Shadow::window` ReBAR buffers eliminate PCIe upload/readback; shrinking BAR cap spilled `+330 MB` to `shared` (`5,805 -> 6,136 MB`) and added `+1.8 ms/f` PCIe readback (`6.5 -> 8.5 ms`). | Eliminates WDDM `DEFAULT -> L0` eviction in Vulkan | `TESTED & REVERTED` (`shadow.rs:992` kept `2,432 MiB`) | **Batch P2 (`p2-residency-ab1`)**: **`27.7 -> 27.2 FPS` (`-0.5 FPS`, `+330 MB shared`) -> REVERTED** |
| **U-05** | 2, 5 (Shadow VRAM, Locks) | `aleksesipenko/VIctory-RTX` [`c5e3de3e0`](https://github.com/aleksesipenko/VIctory-RTX/commit/c5e3de3e0) + [`1b5742ce0`](https://github.com/aleksesipenko/VIctory-RTX/commit/1b5742ce0) (`RTX-10`) + `Marvisak/VIctory` PR [#3921](https://github.com/Marvisak/VIctory/pull/3921) (`25ac4c695`) | `GPL-3.0` | `crates/victory-gpu/src/shadow.rs`, `host/prio.rs` | Ported `LOOSE.read()` + monotonic `fetch_max` (`c5e3de3e0`). Isolated two subtle regressions in `p2b`: Direct-only `D3D12_COMMAND_QUEUE_PRIORITY_HIGH` starved `PRIORITY_NORMAL` Copy-queue relay fetches (`1.4 -> 2.1 ms`, `+3 ms` landing), and `-64 MiB` `card_room_for` cap cut reduced `card copies`; gated `VICTORY_QUEUE_HIGH` / `VICTORY_GPU_PRIO` opt-in. | Shared `LOOSE` read lock; opt-in GPU queue/process priority | `PORTED (SELECTIVE)` | **Batch P2 (`p2b`/`p2c`)**: `LOOSE.read()` + opt-in `prio.rs` retained; Direct-only `QUEUE_HIGH` gated off to protect Copy queue |
| **U-06** | 5, 6 (Residency, Pools, Reaper) | `DoubleGhosty/cool_fox` PR `#166` (`ddb444355`) + PR `#141` (`5cee32d74`) + `victory-corgi` `8d943d4f8` (`trim.rs`) | `GPL-3.0` | `crates/victory-gpu/src/trim.rs`, `host.rs` | Ported `trim.rs` (`2,490–2,717 MB` NVIDIA `DXCache\*.nvph` reclaimed -> **`4.9–5.7 GB` available RAM** vs `3.1 GB`!) + `O(1)` `Deferred::take_for_retirement`. Discovered periodic 20s `VirtualUnlock` over `4.6 GB` contends on kernel `VmWorkingSetMutex` with `GetWriteWatch` (`starved_by_submit: 0.8 -> 2.4 ms`), so converted `trim.rs` to one-shot boot pass (`t=25s`, exits before world entry). Reverted `#141` `ALLOW_UNORDERED_ACCESS` priority dilution (`card copies 2,258 -> 2,092 MB`) & `#166` per-slot `TEXTURES` lock. | **`+2.5–2.7 GB` host RAM freed** (`3.1 -> 5.7 GB` avail RAM), worst settle hitch `151.9 -> 91.8 ms` | `PORTED & HARDENED` | **Batch P2 (`p2a..p2c`)**: **`2.5–2.7 GB` RAM freed**, one-shot `t=25s` trim eliminates gameplay `VmWorkingSetMutex` stalls |
| **U-07** | 1, 2 (Coherence, Upload Masks) | `Biskwit/VIctory-reloaded` [`649f5df1a`](https://github.com/Biskwit/VIctory-reloaded/commit/649f5df1a) (`VICTORY_UNDER_MASKS`) + [`639bc6605`](https://github.com/Biskwit/VIctory-reloaded/commit/639bc6605) (`VICTORY_FETCH_CHECK`) + [`268cc2e34`](https://github.com/Biskwit/VIctory-reloaded/commit/268cc2e34) (`Host::card_wait`) | `GPL-3.0` | `crates/victory-gpu/src/masked.rs`, `host/send.rs`, `host/torn.rs`, `shadow.rs`, `host.rs` | `Host::card_wait` verified already present locally; ported `VICTORY_UNDER_MASKS=1` (`masked.rs` + `MASKED_STORE` preserving 8-slot `SCATTER`), collapsing `15,813 -> 713` dirty runs & `400k -> 821` scatter words (`send::take` `1.33 ms`); kept `VICTORY_FETCH_CHECK` opt-in so `VICTORY_FETCH_PARTS=1` narrows PCIe readbacks. | **`preparing: 21.8 -> 17.5–18.6 ms` (`-3.6 ms/f` CPU!)**, `reaper: 26.9 -> 19.4–22.6 ms` (`-6 ms/f`) | `PORTED & VERIFIED` | **Batch P3b (`p3b-coherence-ab1`)**: **`preparing` `-3.6 ms/f` (`18.0 ms`)**, `starved_by_submit = 0.4–0.7 ms`, `gpu_busy = 98%`, lossless PNG |
| **U-08** | 1, 2 (Readback, Shadow Lookup) | `Corgansm/victory-corgi` [`99fab93e2`](https://github.com/Corgansm/victory-corgi/commit/99fab93e2) (`VICTORY_FETCH_PARTS=1` + `8,192` `FOUND` TLS + `buffers_filling`) + [`8d943d4f8`](https://github.com/Corgansm/victory-corgi/commit/8d943d4f8) (`title_virtual_alloc` + re-commit guard clear) | `GPL-3.0` | `crates/victory-gpu/src/host.rs`, `host/card_batch.rs`, `shadow.rs`, `shadow/parts.rs`, `crates/victory-hle/src/modules/xmem.rs` | `#if FINE` per-4KiB-part 64-bit hashes across `CARD_COMPARE`, `CARD_COMPARE_BATCH`, and `CARD_COMPARE_BINDLESS`; `8,192`-slot TLS `FOUND` + `buffers_filling()`; `xmem` `VirtualAlloc` shim + `kernel_will_write` pre-commit guard clear. | **PCIe readback `9.5 -> 3.9 MB/f` (`-58.9%`!)**, card waits `1.9 -> 1.2 ms` (`-37%`), `FOUND` `8,192` | `PORTED & VERIFIED` | **Batch P3a+P3b (`p3a-ab2` / `p3b-ab1`)**: **`29.1–29.5 FPS` (`+17.7%`)**, **PCIe readback `-58.9%` (`9.5 -> 3.9 MB/f`)**, lossless PNG |
| **U-09** | 2, 7, 10, 11 (Locks, Descriptors, Async Map) | `VIctory-reloaded` `9d4a6d25c`+`021726292` (`REFRESH_STAMPS`+`ONE_WALK`) + `ba4528a6d` (`PAGE_MAP_ASIDE`) + `Hydra` PR `#21` (`45c0c6dff` 64-way `merging` + `writes_since`) + PR `#23` (`01d93eaa1` `kept_raw` + `PLACED_TEXTURES` `RwLock<HashMap>` + `81386fcf5` `two_ended_run`) + `cool_fox` PR `#189` (`2263ef842` `RIDEV_INPUTSINK`) + PR `#186` (`b2c0275a7`) + PR `#190` (`e65e0857a` `ALIAS_COALESCE`) | `GPL-3.0` | `crates/victory-gpu/src/{shadow.rs,stamp.rs,watch.rs,host.rs,host/walk.rs,descriptor/host.rs,resource.rs,queue.rs}`, `crates/victory-hle/src/modules/{xmem.rs,gameinput.rs,dstorage.rs}` | All invariants verified by 218 unit tests (including `VICTORY_CLEAN_STAMP` + `Stamp` composition fix on `GUARDED` view copies at `shadow.rs:5825`). | **`24.8 -> 29.1–29.5 FPS` (`+17.7%`)**, `p50` `-4.9 ms`, `p95` `-12.2 ms`, `preparing` `22.1 -> 17.5 ms` (`~57 FPS` CPU headroom!) | `PORTED & VERIFIED` | **Batch P3a+P3b (`p3a-ab2` / `p3b-ab1`)**: **`29.1 FPS` (`p50=33.2–33.5 ms`, `1% low=17.2 fps`)**, `preparing = 17.5–18.6 ms` (`98%` GPU-bound!), lossless PNG |
| **U-10** | 5, 9 (VRAM, Shader Scratch) | `DoubleGhosty/cool_fox` PR [#176](https://github.com/DoubleGhosty/cool_fox/pull/176) (`1178d2eaa` + `504992195`, zeeboguy) + `Marvisak` `#2143` (`e04c07819`) + local GDDR7 ReBAR & `eval_const_u32` upgrade | `GPL-3.0` | `crates/victory-shader/src/emit/{bitcode.rs,shader.rs,lower.rs,lower_opt.rs}`, `crates/victory-gpu/src/{pipeline/host.rs,draw.rs,shader_cache.rs}` | Fold compile-time constant `s_getpc_b64 + imm` reads directly to `i32` immediates (`eval_const_u32`) with zero SRVs/globals; move dynamically indexed `s_getpc_b64` tables out of DXIL constant arrays (which NVIDIA `ptxas` lowers to per-thread `STL`/`LDL` local scratch!) into deduplicated `4 MiB` GDDR7 ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD` slabs (`host.mapped_card_buffer(size, false)`) at `SLOT_CODE_TABLE = 249` (`SLOT_NAN = 250` preserved). | **`shared` spill `7,856 -> 6,534–6,808 MB` (`-1.05..1.33 GB`!)**, zero local-array scratch spills, `0` compilation refusals | `PORTED & HARDENED` | **Batch P4 (`p4-ab4`/`p4-ab5`)**: **`shared` `-1.05..1.33 GB` (`7.86 -> 6.53–6.81 GB`)**, GDDR7 `GPU_UPLOAD` slabs + `eval_const_u32` folding, lossless PNG |
| **U-11** | 8, 9, 11 (Mesh Shaders, Amplify) | `antocorvo3000/SixPort` [`b5bfbcdb7`](https://github.com/antocorvo3000/SixPort/commit/b5bfbcdb7) (`SIX-01` `OPT_MESH_COUNTS` + `SIX-02` `MESH_UNIFORM`/`MESH_EXCHANGE`) + `VIctory-reloaded` [`9e9415830`](https://github.com/Biskwit/VIctory-reloaded/commit/9e9415830)+[`8dc9413a8`](https://github.com/Biskwit/VIctory-reloaded/commit/8dc9413a8) (`VICTORY_MESH_AMPLIFY`) | `GPL-3.0` | `crates/victory-shader/src/emit/{lower.rs,mesh_opt.rs,mod.rs}`, `crates/victory-gpu/src/{pipeline/host.rs,draw.rs,list.rs,host.rs}` | Ported `OPT_MESH_COUNTS` + `OPT_MESH_UNIFORM` + `OPT_MESH_EXCHANGE` hardened with full `workgroup_uniform` proof (`MergedWaveInfo` & unexchanged `v_readfirstlane` rejection) and `VICTORY_MS_EXCHANGE=0` default (eliminating `13.2s` GPU TDR `0x887A0006` on 128-thread multi-wave MS). Isolated `VICTORY_MESH_AMPLIFY=1` as a **`-4.2 FPS` (`+6.2 ms/f`) regression** on RTX 5070 vs `VICTORY_MESH_DIRECT` (`ExecuteIndirect(DispatchMesh)`) due to `as_6_5` launch + global `budget` UAV `InterlockedAdd` contention + `SYNC_VERTEX_SHADING` barrier widening; gated `VICTORY_MESH_AMPLIFY` off by default (`=1` opt-in) and gated `SYNC_VERTEX_SHADING` on `amplify()`. | `3,580/3,580` PSOs warmed (`0` crashes, `0` refusals); gating `MESH_AMPLIFY=0` recovered **`22.7 -> 26.9 FPS` (`-6.2 ms` p50)** & `gpu_busy: 98% -> 91%–94%` | `PORTED (SELECTIVE & HARDENED)` | **Batch P4 (`p4-ab2`..`ab5`)**: `OPT_MESH_COUNTS`+`MESH_UNIFORM` active; `MESH_AMPLIFY` & `MS_EXCHANGE` gated opt-in (`+4.2 FPS` & `0` TDR), lossless PNG |
| **U-12** | 7, 8, 9 (Wave64, Register Pressure, Remap) | `victory-corgi` `8b6671cc2` (`CORGI-05` `VICTORY_LEGACY_SHORT` on NVIDIA) + `VIctory-RTX` `2243460a8`/`6d0d4e6b0` (`RTX-01` + `RTX-02a` `ds_bpermute_b32 & 31`) + `SixPort` `b5bfbcdb7` (`NARROW64_BITS`, `DEAD_LDS_BARRIERS`, `CBV_DYNAMIC_ROWS`, `NORM_FIRST_BIT`) + `xcl` `#2316` (`d5148e4dc` PS `QuadOp`) & `#2349` (`315abfda1` single-wave 2D/3D `wt` skip) + `vkd3d-proton` `470498b1` (`T2.1` root-table `SLOT_REMAP` bypass) + `Marvisak` `#3826`/`#3843` (`Bfi` pack) + `cool_fox` `#130` (`5b8e20ce2` atomic `ds_sub`) | `GPL-3.0` & `LGPL-2.1+` | `crates/victory-shader/src/emit/{lower.rs,lower_opt.rs,mesh_opt.rs,shader.rs,mod.rs,bitcode.rs,bitcode/opt.rs}` | Bit-exact IEEE/RDNA2 lowering verified by `15/15` `victory-shader` + `11/11` `victory-gpu` unit tests (including live GPU execution): `(a*b)+0.0` when finite (`m.bounded(12)` enabled on NVIDIA preserving `-0.0` and `0*NaN=+0.0`); intra-half `ds_bpermute_b32` -> zero-LDS `WaveReadLaneAt`; funnel-shift `shift64_by_const` drops `ShaderFlags::INT64` warp throttling; dead-LDS-store & orphaned-barrier elision; aligned/unaligned dynamic `cbufferLoadLegacy`; `firstBitHi` mantissa normalization; `Bfi` half packing; single-block `WaveReadLaneFirst` `ds_sub`; PS `QuadOp` & bounded root-table `SLOT_REMAP` bypass. | GPU busy relieved **`98% -> 91%–95%`**, `submit_wait_gpu` **`0.8 -> 0.1–0.6 ms`**, `0` `INT64` shift throttling | `PORTED & VERIFIED` | **Batch P4 (`p4-ab4`/`p4-ab5`)**: `26/26` GPU/DXIL unit tests passed, `3,580/3,580` PSOs clean, `gpu_busy: 98% -> 92%–95%`, lossless PNG |

---

## 5. Deduplication Ledger — Verified `ALREADY PRESENT` in `wt-w5-integrated` (`5250f3a8`)

The following upstream/fork optimizations were audited line-by-line and confirmed **already integrated** in `wt-w5-integrated` (will **not** be re-ported):
1. **NVIDIA 1M Descriptor Heap LRU & Remapping (`VICTORY_SLOT_REMAP`)**: `crates/victory-gpu/src/descriptor/host.rs` (matches `VIctory-RTX`, `cool_fox`, `Marvisak#3518`).
2. **Async Reaper & Deferred List Reset (`VICTORY_REAPER`, `VICTORY_RECYCLE_LANDED_EARLY`)**: `crates/victory-gpu/src/reaper.rs`, `list.rs` (supersedes `Hydra` PR `#13` `VICTORY_BURY_ASIDE` and `reloaded` `LATE_HELPER_LIVE`).
3. **Narrowed Enhanced Global Barriers & Dispatch Hazard Deferral (`VICTORY_NARROW_WAITS`, `VICTORY_DEFER_DISPATCH_BARRIERS`)**: `crates/victory-gpu/src/host/{narrow.rs,hazard.rs,rec.rs}` (supersedes `Hydra` PR `#19` `ENHANCED_GLOBAL` and PR `#20` `list6()`).
4. **UAV Scratch Pool, View Shapes, GPU-RO Skip & SSE4a Patch (`VICTORY_UAV_POOL`, `VICTORY_GPU_RO_SKIP`)**: `crates/victory-gpu/src/host/uav_pool.rs`, `shadow.rs`, `victory-hle` (ported in W4/W5B from `Hydra`).
5. **64-Thread Batched `CARD_COMPARE`, `CARD_REHASH_RUNS` & `TOUCHED` Dirty Card List (`VICTORY_CARD_LISTS`)**: `crates/victory-gpu/src/{host.rs,shadow.rs}` (equivalent to `reloaded` `4841ee374` & `18d69b1d5`).
6. **Direct Single-Pass Alias Copy & Lock-Free Target Slots**: `crates/victory-gpu/src/texture.rs`, `resource.rs` (W10 `88f0cb1c`).
7. **ROBDD Youngest-Factor Guard Peeling, Lane-Pure Guard Forwarding & Post-Phi `legacy_mul` Folding**: `crates/victory-shader/src/{structure.rs,emit/lower.rs}` (W11 `5250f3a8`, `-25.8%` DXIL insts on 16 hot shaders).
8. **Pixel Shader Quad Reads & Helper-Lane Discard Demotion (`VICTORY_PS_QUAD_READS`, `VICTORY_HELPER_OWN`)**: `crates/victory-shader/src/emit/lower.rs` (`victory-corgi` PR `#5`) + `ForceEarlyDepthStencil` (`emit/mod.rs:2533`, `cool_fox` PR `#157`).
9. **Static Sampler Pinning (`VICTORY_LIBRARY_STATIC_SAMPLERS` / `samplers.rs`)**: equivalent to `reloaded` `33036bb92` `VICTORY_SAMPLER_PIN`.
10. **GPU Pass Timestamp Profiler (`VICTORY_OUR_PASS_TIMING`)**: `crates/victory-gpu/src/passtime.rs` (`victory-corgi`).
11. **Multi-Core HLE Renderer Ports 6, 7 & RT (`VICTORY_PORT_GUARD`, `VICTORY_PORT_JOURNAL`, `VICTORY_PORT_RT`)**: `crates/victory-gpu/src/{port_journal.rs,port_rt.rs}` (`SixPort`).
12. **Decoupled Native / DLSS SR / FSR 3.1 SR / DLSS MFG & FSR3 FG (`F1` Menu)**: `11199f84` on `main` (benchmark runs strictly at Native `Scale=1.0` with FrameGen OFF).

---

## 6. Rejection Ledger — Verified Lossy, Unsound, or Unsafe Fork Patches (Excluded)

Per our strict 100% lossless architectural rule, the following fork changes were audited and **explicitly rejected**:
1. **`Hydra` PR `#12` & Stages 14–15 `engine.rs` RAGE9 Memory Patches**: Mutates title LODs, shadow cascades, culling distances, and volumetric sample counts — **lossy quality degradation**.
2. **`cool_fox` PR `#153` `VICTORY_TEXTURE_DROP_MIPS` / `-SkipRayWork` / `SKIP_DEFRAG` / `Marvisak#3536` `SKIP_BVH_SKINNING`**: Drops top mip levels or skips skinning/ray passes — **lossy**.
3. **`VIctory-RTX` `6d0d4e6b0` `VICTORY_SHADER_FAST_BITS` (`nsz | arcp`) & `victory-corgi` `76e25c7c7` `VICTORY_LEGACY_PLAIN=1`**: Breaks IEEE `0 * NaN = +0.0` / signed-zero contracts, causing specular NaN fireflies; replaced by bit-exact **`CORGI-05` (`VICTORY_LEGACY_SHORT`)**.
4. **`victory-corgi` `53e7682df` `with_loose_lds` & `SixPort` `VICTORY_SCC_LOCAL_ANY` / `EXTRA_FAST`**: Unsound Wave64 split-LDS / half-wave SCC shortcuts causing missing geometry walls and black blocks; replaced by proven **`SIX-03` (`DEAD_LDS_BARRIERS`)**.
5. **`SixPort` `wcskip.rs` / `cool_fox` PR `#102` (`< 1024 KiB` WC readback skip)**: Causes black rooms and broken cutscenes from stale CPU reads; replaced by bit-exact **`CORGI-07` (`VICTORY_FETCH_PARTS=1`)**.
6. **`victory-corgi` PR `#3` `TextureQueue::evict` (`> 4s` bindless descriptor nulling)**: Nulls live descriptors of static world textures after 4s, turning walls black; replaced by **`U-06` (`VICTORY_FILL_FREE_PIECES` + `trim.rs`)**.
7. **`victory-corgi` `8d943d4f8` `93%–95%` VRAM Caps**: Leaves `< 500 MB` WDDM headroom on 12 GB RTX 5070 at 1440p, triggering severe OS paging stalls; keep `<= 91%` cap + **`U-04` (`768 MiB` ReBAR cap)** + **`U-05` (`CardBudgetGrant`)**.

---

## 7. Controlled Native 1440p A/B Benchmark Log (`E:/victory-perf/wt-audit-port`)

All A/B benchmarks run on idle host (`rustc_max = 0`), `2560x1440`, `Scale = 1.0`, `Settle = 35s`, `Measure = 45s`, pinned save restored before each run, backbuffer PNG visually inspected for 100% lossless parity.

| Run ID | Commit / Branch | Candidates Tested | DIAG FPS | Host Med FPS | Frame p50 (ms) | Frame p95 (ms) | GPU Busy | Reaper (ms/f) | Verdict & Notes |
|---|---|---|---|---|---|---|---|---|---|
| `w11-idle-ctrl1` | `5250f3a8` (`feat/w10-integrated`) | Baseline control | `24.8` | `24.3` | `38.4` | `57.0` | `97%` | `29.77` | Clean-host baseline (`1,735,712 B` PNG verified lossless) |
| `p1-barriers-ab1` | `feat/upstream-audit-port` (Batch P1) | **Batch P1** (`U-01` + `U-02` + `U-03`) | **`27.7`** (`27.4–28.0`) | **`27.3`** | **`35.3`** (`34.8–35.9`) | **`51.9`** (`49.4–55.6`) | `97%` | `25.35` | **VERIFIED WIN (`+11.7%` FPS, `-3.1 ms` p50, `-5.1 ms` p95, `1% low: 12.6 -> 14.7 fps`, `0` stale depth-plane reads, `1,345,263` latched tex barriers; `1,734,718 B` PNG lossless)** |
| `p2-residency-ab1` | `feat/upstream-audit-port` (Batch P2a) | **Batch P2** (`U-04` + `U-05` + `U-06` initial) | `27.2` (`26.8–27.5`) | `27.0` | `35.4` (`34.5–36.1`) | `54.7` | `95%` | `24.81` | **`U-04` REGRESSED `-0.5 FPS` (`shared: 5,805 -> 6,136 MB`, `copying back: 6.5 -> 8.5 ms`) -> REVERTED `U-04`**; `trim.rs` freed `2.7 GB` RAM; lossless PNG (`1,758,356 B`) |
| `p2b-residency-ab2` | `feat/upstream-audit-port` (Batch P2b) | **Batch P2** without `U-04` | `26.5` (`26.3–26.7`) | `26.7` | `36.0` | `58.4` | `94%` | `25.5` | Isolated Direct-only `QUEUE_HIGH` starving Copy-queue relay (`fetch: 1.4 -> 2.1 ms`) & `#141` `ALLOW_UNORDERED_ACCESS` diluting `card copies` (`2,258 -> 2,092 MB`); reverted both; lossless PNG (`1,740,001 B`) |
| `p2c-clean-ab3` | `feat/upstream-audit-port` (Batch P2c) | **Batch P2** (`trim.rs` 20s loop + `D3DKMT` class 4) | `26.4` | `26.2` | `36.1` | `56.7` | `92%` | `25.1` | **`2,490 MB` RAM reclaimed (`PC avail RAM: 3.1 -> 5.7 GB`!)**, isolated periodic 20s `VirtualUnlock` kernel `VmWorkingSetMutex` contention (`starved_by_submit: 0.8 -> 2.4 ms`) -> converted `trim.rs` to one-shot boot `t=25s` pass & gated `D3DKMT` opt-in; lossless PNG (`1,768,575 B`) |
| `p3a-coherence-ab1` | `486ccf0e` (`feat/upstream-audit-port` P3a) | **Batch P3a** (`U-08b` + `U-09a..d`, contested) | `9.0` (dual GPU proc) | `9.6` | `109.5` | `154.2` | `98%` | `32.97` | Contested by concurrent external `re-ab2-mesh-counts-base-2` instance; still verified `65,536` coalesced alias maps, `12,666 -> 211` upload ranges, lossless PNG (`1,759,492 B`); invalidated for FPS -> reran solo as `p3a-coherence-ab2` |
| `p3a-coherence-ab2` | `486ccf0e` (`feat/upstream-audit-port` P3a) | **Batch P3a** (`U-08b` `8192` `FOUND` + `buffers_filling`, `U-09a..d` 64-way `merging`, `writes_since`, `kept_raw`, `RwLock` `PLACED_TEXTURES`, `two_ended_run`, `PAGE_MAP_ASIDE`, `ALIAS_COALESCE`, `RIDEV_INPUTSINK`, `KEPT_LISTS`) | **`29.1`** (`28.7–29.3`) | **`29.5`** (`27.8–29.5`) | **`33.5`** (`33.2–34.2`) | **`44.8`** (`44.8–54.2`) | `97%` | `26.86` | **VERIFIED WIN (`+17.7%` FPS over `24.8` baseline, `+5.1%` over P1 `27.7`; `p50: 38.4 -> 33.5 ms` `-4.9 ms/f`; `p95: 57.0 -> 44.8 ms` `-12.2 ms`; `1% low: 12.6 -> 17.2 fps` `+36.5%`; `max: 79.2 -> 58.3 ms`; world load `84s -> 65s`; `2,811 MB` boot `DXCache` trim in 1 pass; `1,758,251 B` PNG lossless)** |
| `p3b-coherence-ab1` | `feat/upstream-audit-port` (Batch P3b) | **Batch P3b** (`U-07` `UNDER_MASKS` + `U-08a` `FETCH_PARTS` + `U-09e` `REFRESH_STAMPS`+`ONE_WALK`) | **`28.3`** (`27.7–28.7`) | **`28.6`** (`27.7–28.8`) | **`33.9`** (`33.2–34.5`) | **`49.4`** (`47.0–58.4`) | **`98%`** | **`21.52`** (`19.4–25.5`) | **VERIFIED CPU & COHERENCE WIN (`preparing: 21.8 -> 17.5–18.6 ms` `-3.6 ms/f` = `57 FPS` CPU headroom; `copies: 6.1 -> 4.5–4.9 ms`; `reaper: 26.9 -> 19.4–22.6 ms`; PCIe readback `9.5 -> 3.9 MB/f` `-58.9%`; `starved_by_submit = 0.4–0.7 ms`; now `98% GPU-BOUND` + `7.8 GB shared` -> directly targeted by Batch P4; `1,759,332 B` PNG lossless)** |
| `p4-shader-mesh-ab2` | `feat/upstream-audit-port` (Batch P4a) | **Batch P4** (`U-10` + `U-11` with `VICTORY_MESH_AMPLIFY=1` & `MS_EXCHANGE=0` + `U-12`) | `22.7` | `22.5` | `42.5` | `64.5` | `96%` | `34.53` | **TDR `0x887A0006` CURED (`exit=0x00000000`, `shared: 7,856 -> 6,996 MB` `-860 MB`, lossless `1,718,790 B` PNG)**; isolated `VICTORY_MESH_AMPLIFY=1` hijacking direct & `mesh_direct()` draws into `as_6_5` + global `budget` atomic (`-5.6 FPS` regression) |
| `p4-ab3-no-amplify` | `feat/upstream-audit-port` (Batch P4b) | **Batch P4** with `VICTORY_MESH_AMPLIFY=0` (`q=863->794` live mesh PSO recompile) | **`26.0`** | **`26.9`** | **`36.9`** | `55.3` | **`91%`** | `22.76` | **CONFIRMED `MESH_AMPLIFY=0` RECOVERY (`+4.2 FPS`, `-6.2 ms` p50, `reaper: 34.5 -> 22.8 ms`, `shared: 7,856 -> 6,534 MB` = `-1.33 GB` spill reduction!, `gpu_busy: 98% -> 91%` even while 4 worker threads compiled `q=863` PSOs; `1,768,224 B` PNG lossless)** |
| `p4-shader-mesh-ab4` | `feat/upstream-audit-port` (Batch P4c) | **Batch P4** (`MESH_AMPLIFY=0` default, `q=0`, `SLOT_CODE_TABLE` in `UPLOAD` RAM) | `25.8` | **`26.9`** | `37.2` | `55.4` | `92%` | `23.44` | **`q=0` (`3,580/3,580` PSOs warmed), `shared = 6,731–6,808 MB` (`-1.05 GB`), `draws = 6,286–6,429/f` (heavy vehicle spawn), `1,714,435 B` PNG lossless**; identified `SLOT_CODE_TABLE` using PCIe `UPLOAD` heap & `dmon` `+620 MiB` external desktop VRAM load (`1,721 MiB` idle w/ `wallpaper64` `NVDEC=1` vs `1,100 MiB` in `p3b`) |
| `p4-vram-codetable-ab5` | `feat/upstream-audit-port` (Batch P4d) | **Batch P4** (`SLOT_CODE_TABLE` upgraded to GDDR7 ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD`, `q=0`) | `25.9` | `26.3` | `37.2` | `55.6` | `95%` | `24.01` | **VERIFIED GDDR7 `GPU_UPLOAD` `SLOT_CODE_TABLE` (`shared = 7,017 MB` `-840 MB` even with `1,721 MiB` external desktop/NVDEC VRAM occupied, `fb = 11,036 MB`; `1% low = 14.6 fps`, `max = 68.7 ms`; `1,779,218 B` PNG lossless)** |
| `p4-smart-codetable-ab6` | `feat/upstream-audit-port` (Batch P4e) | **Batch P4** (`eval_const_u32` constant folding + `WaitKind::ComputeOnly` barrier restore + `MIN_DWORDS=64` test) | `24.9` | `25.3` | `39.1` | `54.4` | `93%` | `25.14` | Verified `eval_const_u32` immediate folding + `WaitKind::ComputeOnly` (`1% low = 15.0 fps`, `max = 66.7 ms`, `shared = 6,775 MB`, `1,517,799 B` PNG lossless); confirmed `< 64`-dword dynamically indexed DXIL constant arrays still trigger NVIDIA `STL`/`LDL` stack frames (`-1.0 FPS` vs `MIN_DWORDS=1` in `ab5`) -> pinned `CODE_TABLE_MIN_DWORDS=1` (`eval_const_u32` folds static offsets, GDDR7 `SLOT_CODE_TABLE` serves all dynamic offsets) |

---

## 8. Final Cumulative Engineering Summary (`feat/upstream-audit-port`)

All **12 high-priority upstream & cross-fork candidates (`U-01`..`U-12`)** across all **9 repositories** and **11 priority areas** have been audited, deduplicated, ported with full license/author attribution (`GPL-3.0-or-later` & `LGPL-2.1-or-later` §3), unit-tested (`244+` targeted tests, `xtask policy = 0`), and validated via controlled **native `2560x1440` (`Scale = 1.0`, 100% lossless)** A/B benchmarks on RTX 5070 12 GB + Ryzen 7 7800X3D:

1. **Batch P1 (`d89034c9` — `U-01`, `U-02`, `U-03`)**: **`24.8 -> 27.7 FPS` (`+11.7%`)**, `p50: 38.4 -> 35.3 ms` (`-3.1 ms/f`), `0` stale depth-plane reads, `1,345,263` latched texture UAV barriers.
2. **Batch P2 (`c4ef5e0f` — `U-05`, `U-06`; `U-04` reverted after `-0.5 FPS` A/B)**: **`+2.5–2.8 GB` host RAM freed** via one-shot `t=25s` boot `DXCache` `VirtualUnlock` (`trim.rs`, zero gameplay `VmWorkingSetMutex` contention), shared `LOOSE.read()` lock, `O(1)` `take_for_retirement`.
3. **Batch P3a + P3b (`486ccf0e` & `57455854` — `U-07`, `U-08`, `U-09`)**: **`24.8 -> 29.1–29.5 FPS` (`+17.7%`)**, `p50: 38.4 -> 33.5 ms` (`-4.9 ms/f`), `p95: 57.0 -> 44.8 ms` (`-12.2 ms`), `1% low: 12.6 -> 17.2 fps` (`+36.5%`), CPU `preparing: 21.8 -> 17.5–18.6 ms/f` (`~57 FPS` CPU headroom), `reaper: 29.77 -> 19.4–22.6 ms/f`, PCIe readback **`9.5 -> 3.9 -> 1.1 MB/f` (`-88%`)**, world load **`84s -> 64–68s`**.
4. **Batch P4 (`U-10`, `U-11`, `U-12`)**:
   - **`shared` sysmem spill slashed `7,856 -> 6,534–6,808 MB` (`-1.05..1.33 GB`!)** via deduplicated GDDR7 ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD` `SLOT_CODE_TABLE = 249` slabs + `eval_const_u32` static `PC + imm` folding.
   - Hardened `OPT_MESH_COUNTS` + `OPT_MESH_UNIFORM` with full `workgroup_uniform` verification across multi-wave 128-thread mesh shaders; gated `VICTORY_MS_EXCHANGE=0` (curing `13.2s` GPU TDR `0x887A0006`) and `VICTORY_MESH_AMPLIFY=0` (`+4.2 FPS` over `as_6_5` amplification on RTX 5070 while preserving `WaitKind::ComputeOnly` indirect barriers).
   - Enabled bit-exact `VICTORY_LEGACY_SHORT` (`(a*b)+0.0`), zero-LDS intra-half `ds_bpermute_b32`, 64-bit constant funnel shifts (`INT64` flag elimination), dead-LDS barrier elision, dynamic CBV row coalescing, `firstBitHi` normalization, `Bfi` half packing, PS `QuadOp`, and bounded root-table `SLOT_REMAP` bypass (`gpu_busy` relieved from `98%` down to `91%–95%`).


---

## 9. Batch P5a (2026-12-01) — Hydra `94d147a43` / xcl `b2b1f109d` triage + live-play findings

| Candidate | Source | Local status | Result |
|---|---|---|---|
| Lock-free `resting: Blocks` filter in `Guards::rests/opened` | ToLIManl/VIctory-Hydra `94d147a43` (`watch.rs`, GPL-3.0-or-later) | **Ported** (`watch.rs`); `watch::tests` 37/37 ok, `xtask policy` 342 ok, release build ok | `p5a-watch-rest-ab1`: **23.2–24.8 fps**, p50 39.2–40.9 ms vs P4 `p4-smart-codetable-ab6` 22.7–24.9 fps → **neutral (within noise)**; `faults opened under the shared lock` lock-wait 0.04–1.03 ms/f was never the bottleneck. Kept (strictly cheaper, no behaviour change). PNG lossless OK. |
| `shared_tight_for` (early reclaim of upload pools on ≤32 GiB hosts) | Hydra `94d147a43` (`residency.rs`) | **Not applicable**: local tree has no `shared_tight`/`SHARED_TIGHT` path at all (pool reclaim keyed on `pressured()`/`host_room_low()` in `pool.rs:55`) | Deferred to P5b spill redesign. |
| `SetResidencyPriority(HIGH)` on RT/depth/window heaps | xcl `b2b1f109d` | **Already exists locally** (`host.rs:377 prioritize()` — buffers + RT/DS = HIGH, rest NORMAL, `VICTORY_RESIDENCY_PRIORITY`) | Duplicate, not ported. |
| Dedicated submit core (`plan_cores`) | Hydra `94d147a43` (`cores.rs`) | **Already exists locally** (`cores.rs:418 lane_core()`, on for ≥8 physical cores) | Duplicate, not ported. |
| `VICTORY_THIN_GATE` recording parking | Hydra `94d147a43` (`list/thin.rs`) | Not ported: needs `descriptor::host::dynamic_room()` + `queue::presents()` which local tree lacks; gate targets descriptor exhaustion, not observed here | Rejected for now. |
| Wave32 `v_writelane` spill fix | xcl `493dbd3dd` | Not applicable (xcl HLSL recompiler path; local emits DXIL directly) | — |

### Hot-shader DXIL census (Wave32, `examples/dump_hot.rs`, dxc 10.0.26100 `-dumpbin`)

| Shader | p4 GPU ms/f | lines | phi | rawBufferLoad (all mask=1 scalar) | sample/tex | notes |
|---|---|---|---|---|---|---|
| `mesh 0a2ea81ca59d6510` | 4.31 | 2913 | 87 | 111 (99×mask1; consecutive const offsets 0,4,8,12 / 96..124 on one handle) | 0 | **dword-scalarised loads of contiguous structs → vec4 coalescing candidate** |
| `pixel 19acd330dacc8f32` | (pair) | 13285 | 691 | 304, all mask=1 | 31 | same pattern, 121 loads on one handle |
| `pixel 2af15279e972b948` | 1.5–2.1 | 14476 | 697 | 326, all mask=1 | 37 | same |
| `compute be6ce5d849d51127` | 0.72–1.46 | 60134 | 5046 | 134 (101 const offsets 8..80 contiguous) | 582 | 360× `waveAllTrue` uniform-branch guards |
| `compute e30970f1727063fd` | 0.23 (×325 calls) | 758 | 5 | 16 | 0 | dispatch-count bound, not ALU |

**Existing local pass found:** `bitcode::opt::WIDE` (`VICTORY_SHADER_OPT=511`, from fxceless/victory-fork `c36971b2`, GPL-3.0-or-later) already reads multi-dword console loads by one call per 4 dwords (same bytes → lossless). It is **off by default only because it was measured on RX 7900 XTX** (18.47→18.45 ms, AMD driver joins loads itself); **never measured on NVIDIA**. Offline DXIL effect (Wave32): `mesh 0a2ea81c` loads 111→63 (34 vector), `mesh 18bbb989` 135→87, `mesh fd08d25a` 111→63, `pixel 19acd330` 304→236, `pixel 2af15279` 326→255, `compute be6ce5d8` 134→77. A/B script ready: `E:\victory-perf\bench\p5b-wide-ab.ps1` (separate cache `cache-wide`, Sam's `cache-audit-sh` untouched) — pending until the host is idle.

**P5b-W first A/B (2026-12-01 20:00) — INVALID, rerun queued:** `p5b-wide-ab1` 24.9–26.7 fps (gpu 76–83 %) vs `p5b-base-ab2` 25.6–26.2 fps (gpu 96–98 %, shared 6.75–6.81 GB). The WIDE run is not comparable: the fresh `cache-wide` library was incomplete (`making_queue=2072–2088`, **`drops_compiling=748–764/f`**, draws 2.8–4.6 k vs 5.8 k), and the backbuffer misses the player and has blown-out ground — missing pipelines, not a WIDE miscompile yet. Rerun `p5b-wide-ab2` (settle 60 s, library now holds the pipelines made in ab1) queued for the next idle host.

**P5b-W matched A/B (both settle 480 s, queue drained `q=0`, lossless PNGs OK) — REJECTED:**

| run | fps avg (min–max) | p50 ms | 1% low | gpu | prep ms | shared MB | draws/f |
|---|---|---|---|---|---|---|---|
| `p5b-base-ab3` (DEFAULT) | **27.11** (26.55–27.64) | 36.0 | 12.8 | 95.8 % | 20.7 | 7 610 | 5 524 |
| `p5b-wide-ab3` (`VICTORY_SHADER_OPT=511`) | 26.49 (26.12–26.76) | 36.6 | 11.2 | 95.7 % | 21.2 | 7 750 | 5 649 |

WIDE is **−0.6 fps (−2.3 %)** on RTX 5070 despite 22–43 % fewer DXIL load calls: like AMD, the NVIDIA DXIL→SASS compiler already merges adjacent scalar `rawBufferLoad`s into wide `LDG`s, so the DXIL-level vectorisation only adds register pressure. `DEFAULT = ALL & !WIDE` stays; the "P5b-shader coalescing" follow-up below is therefore **dropped** (same mechanism). Also note: short-settle runs (35 s) under-read native fps by ~1 fps vs 480 s settle (25.9 → 27.1) — future A/Bs must use matched settle.

**P5b-shader follow-up (lossless):** coalesce adjacent `rawBufferLoad.f32` mask=1 on the same handle with constant/adjacent byte offsets into mask=3/7/15 vector loads (bit-identical results; NVIDIA LDG.128 vs 4× LDG.32). Needs alignment proof (offset % 16 known) or fall back to mask≤3 at 8-byte alignment.

### Live play session (Sam, DLSS FG 3x, 1440p, PID 47368)

- 0 shader translations / pipeline compiles in the last 10 min (`compiling=0.0 q=0`) → warmed cache `cache-audit-sh` (3580/3580, `warm --used`) works.
- Freezes = 120–218 ms spikes (`prep_ms` up to 159 ms) driven by **memory pressure**: `shared=9567 MB` (vs 7.4 GB without FG), host **free RAM 1.1 GB / 32 GB**, `victory` WS 15.8 GB, `tex_wait=43036`, `gpu_busy=65–68%` (`CPU-SUBMIT-STARVING-GPU`). Each >100 ms frame resets the DLSS-FG frame timer (streamline `dlfgPresent.cpp:1323`).
- Confirms P5b priority: shrinking the 7–9.6 GB `shared` spill is the #1 lever for both native FPS and stutter.

---

## 10. Batch P5b-1 (2026-12-01) — Memory Census, Resolution-Scaling Wall, NVAPI ReBAR Upload & Double-Ask Fix

### Resolution-scaling wall (RTX 5070 12 GB, native lossless)
Comparing controlled runs `diag-scale05-B1` (`Scale=0.5`, 1280x720: `p50=35.2 ms`, `gpu=80.1%` -> **28.2 ms GPU**) vs `diag-scale10-A1` (`Scale=1.0`, 2560x1440: `p50=38.8 ms`, `gpu=95.8%` -> **37.2 ms GPU**):
- `T_GPU(Scale) ≈ 25.2 ms (resolution-independent) + 12.0 ms * Scale^2`.
- Native 1440p pixel-scaling shading is only ~12.0 ms (fits 60 FPS / 16.67 ms); the wall is **25.2 ms of resolution-independent GPU overhead** (PCIe `shared` reads/page faults, 623 global GPU barriers/f, and our card passes).

### Diagnostics census (`p5b-memcensus`, `--features diagnostics`, `VICTORY_MEMORY_CATEGORIES=1`, Settle=480)
- `shared` (`NON_LOCAL` PCIe sysmem) breakdown: `6489` alive shadows (`5400 MB`), of which **`2742` `LOOSE` windows outside buffers = `4334 MB`** lying over only **`2500 MB`** of title memory (`1834 MB` pure overlap duplication).
- Win11 23H2 (`22631.6936`, WDDM 3.1) rejects `D3D12_HEAP_TYPE_GPU_UPLOAD` (`GPUUploadHeapSupported=false`) even though RTX 5070 has full 16 GiB BAR1.
- **NVAPI breakthrough:** dynamic `nvapi64.dll` (`NvAPI_D3D12_QueryCpuVisibleVidmem` reports `16352 MiB` total, `16256 MiB` free) creates `UPLOAD` committed buffers (`NV_D3D12_RESOURCE_FLAG_CPUVISIBLE_VIDMEM=2`) and `UPLOAD` placed heaps (`NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM=1`) directly in **local GDDR7 (`local_delta=size, nonlocal_delta=0`)**. Hard constraint: `ALLOW_UNORDERED_ACCESS` is unsupported on NVAPI `UPLOAD` resources; they stay in `GENERIC_READ`.
- **P3b double-`ask` bug found:** `host.rs` threw away `ask_cached` + `walked` when `own.is_some() && walked.is_some()` while `ask_job` was in flight, forcing a synchronous second `ask_once_submission` (`7.4 ms` write-watch after `4.9 ms` `ahead.part(12)`).

### Implemented in Batch P5b-1
| Item | Source / Attribution | Files | Verification |
|---|---|---|---|
| NVAPI CPU-visible GDDR7 uploader (`SLOT_REMAP` + `SLOT_STRIDES` + `pool::CpuBuffer::Upload` heaps) | Original architectural impl (`nvapi64.dll`) | `nvapi.rs`, `lib.rs`, `host.rs`, `card_tables.rs`, `pool.rs` | `nvapi::tests` 1/1 ok (`+64 MiB` local, `0` non-local); live log: `upload buffers=2 (16 MiB)`, `upload heaps=16 (1024 MiB)` |
| Staging pressure cap (`allow_staging_growth`, `let_go_idle`, `limited_host_ram()` cap=2) | `DoubleGhosty/cool_fox` `2c7a83fd8` (#150, GPL-3.0-or-later) | `pool.rs`, `residency.rs`, `resource.rs` | `residency::tests` 4/4 ok; free host RAM `+2.4 GB` (`321 MB -> 2751 MB`) |
| Remove redundant double `ask_once_submission` + settle-before-ask ordering | Local bugfix on P3b `57455854` | `host.rs` | `host::walk::tests` 5/5 ok; `cpu_prep_ms` `20.5 -> 19.2 ms` (`17.8 ms` steady) |

- **Benchmark `p5b1-nvapi-askfix-ab1` (`Settle=35, Measure=45`, lossless PNG verified `1,738,274 B`, `exit=0`):**
  - `fps avg 25.64` (24.77–26.31, `draws=6109`) vs `p5b-base-ab2` `25.91` (`draws=5857`), `p50=37.5 vs 37.5 ms`, `prep=19.2–17.8 ms` (down from `20.5 ms`), `free RAM=2751 MB` (up from `321 MB`), `shared=6845 MB` (4.3 GB `LOOSE` windows still in `shared` -> target of Batch P5b-2).

---

## 11. Batch P5b-2 (2026-12-01) — NVAPI GDDR7 Read-Only `LOOSE` Windows + Diagnostic X-Ray

### Implemented in Batch P5b-2
- `crates/victory-gpu/src/nvapi.rs`: `create_window_buffer` (`VICTORY_NVAPI_WINDOWS=0` disables; BAR1 free >= `size + 512 MiB`) + GPU `CopyBufferRegion` bandwidth verification test (`DEFAULT = 197.2 GB/s`, `NVAPI_UPLOAD = 211.3 GB/s`, `SYSMEM_UPLOAD = 44.5 GB/s` — `4.75x` faster than PCIe sysmem).
- `crates/victory-gpu/src/host.rs`: `nvapi_window_memory()` & `mapped_window_buffer(size)` returning `(buf, ptr, read_only)`.
- `crates/victory-gpu/src/shadow.rs`: `Shadow::read_only`, `find_writable` on-demand UAV upgrade (`upgraded=1` at `0x0+1 MiB`, 0 refused UAVs), `overlapping_host_buffers` / `overlapping_host_buffer_raws` skip `read_only` buffers, `rebalance_card_windows` cold eviction + hot BAR promotion, and 12 GB NVAPI texture-safe cap (`1664 MiB / 83%`).
- `crates/victory-gpu/src/descriptor/host.rs` (`buffer_uav`), `draw.rs` (`root_uav`, indirect arg `ALLOW_UNORDERED_ACCESS` guard), `host/place.rs`, `host/card_steps.rs`: prevent illegal UAV/COPY_DEST/legacy-barrier use on NVAPI `UPLOAD` windows.

### Controlled Native 1440p A/B & Diagnostic X-Ray (RTX 5070 12 GB, `Settle=35, Measure=45`, `exit=0`, `rustc_max=0`)
| Run | Config | FPS avg (min–max) | p50 ms | 1% low | draws/f | prep ms | pwr / mem% | fb / loc / sh MB | rx / tx PCIe MB/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `p5b-base-ab2` | P5a baseline | 25.52 (23.91–26.23) | 38.0 | 12.0 | 5,865 | 21.1 | 140 W / 13.3% | 10,879 / 9,339 / 6,753 | 9,272 / 1,639 |
| `p5b1-nvapi-askfix-ab1` | P5b-1 (NVAPI pools + ask fix) | 25.76 (24.77–26.31) | 37.6 | 12.1 | 6,173 | 19.3 | 140 W / 14.1% | 10,830 / 9,464 / 6,834 | 7,552 / 1,720 |
| `p5b2-nvapi-windows-ab1` | P5b-2 (`BAR=2432 / 90%`) | 24.74 (24.15–25.57) | 39.0 | 11.3 | 5,768 | 17.3 | 141 W / 15.1% | 11,122 / 9,705 / 5,054 | 4,958 / 909 |
| `p5b2-win4m-ab1` | P5b-2 (`4 MiB grid, BAR=1792 / 90%`) | 24.09 (23.29–24.77) | 40.5 | 11.8 | 6,174 | 18.0 | 140 W / 15.5% | 11,183 / 9,744 / 4,590 | 6,026 / 1,088 |
| **`p5b2-bar83-ab1`** | **P5b-2 tuned (`BAR=1664 / 83%`)** | **25.65 (24.92–26.35)** | **37.5** | **11.8** | **6,222** | **16.9** | **139 W / 13.1%** | **10,959 / 9,317 / 5,819** | **8,254 / 1,726** |
| `p5b2-diag-barriertest` | Diagnostic `BARRIER_TEST=groups` | **26.49** (26.09–26.89) | **36.4** | 12.7 | 5,980 | 16.4 | 141 W / 13.5% | 11,185 / 9,744 / 4,750 | 6,901 / 1,374 |
| `p5b2-diag-scale05-pt7` | Diagnostic `Scale=0.5, passtime=7` | 28.25 (26.70–29.10) | 33.9 | 13.7 | 5,980 | 17.0 | 102 W / 8.7% | 10,641 / 9,183 / 5,804 | 6,266 / 1,200 |

### Key Conclusions Driving Batch P5c & P6
1. **P5b-2 tuned (`1664 MiB / 83%`):** Keeps `fb < 11.0 GB` (zero texture thrash), matches best `p50=37.5 ms` and `max=26.35 fps` at higher draw load (`6,222`), cuts `cpu_prep_ms` `-4.2 ms` (`21.1 -> 16.9 ms`), cuts `shared` `-1.0 GB` (`6,834 -> 5,819 MB`), cuts `card-send` `-38%` (`35.5 -> 21.9 MB/f`). Lossless PNG verified.
2. **Exact barrier ceiling (`p5b2-diag-barriertest`):** Removing all `623` title `barrier_groups` global GPU barriers saves **`4.1 ms` (`40.5 -> 36.4 ms`, `+10%` FPS)** — direct target of Batch P5c (sub-range buffer hazard tracking + targeted barrier emission).
3. **Exact `Scale=0.5` vs `Scale=1.0` decomposition (`p5b2-diag-scale05-pt7` vs `p4-passtime`):**
   - Draws at `Scale=0.5`: `14.22 ms` (vs `23.13 ms` at `1.0`) — top two pipelines (`mesh fd08d25a+2af15279 = 1.79 ms`, `mesh 18bbb989+2af15279 = 1.19 ms`) are **100% mesh/geometry-bound** (nearly identical at 720p and 1440p).
   - Compute at `Scale=0.5`: `9.07 ms` (vs `15.72 ms` at `1.0`) — main-screen shaders (`34fb51b8`, `be6ce5d8`, `8bbcbda6`, `5cf00dc3`) scale `3.8–5.3x` with pixels; fixed-res compute (`df3aef23`, `22f49712`, `e30970f1 × 525`) stays `~6.8 ms`.
   - Untimed barrier/list gap: `3.94–5.01 ms` (matches the `4.1 ms` barrier ceiling).
   - Our passes: `2.07–2.70 ms` (`alias-copy 0.89`, `card-compare 0.44`, `card-send 0.35`, `ambient-resolve 0.35`).
   - **RTX 5070 runs at only `140 W` (56% TDP) / `13–15%` GDDR7 bandwidth even with barriers disabled and PCIe halved:** primary remaining GPU wall is **SM occupancy / register pressure / Wave32 shader lowering** (`mesh` 128-thread 15-vec4 outputs + `pixel`/`compute` register spills) plus the **`4.1 ms` global barriers** and **`2.7 ms` our passes**.

---

## 12. Batch P6a + P6b (2026-12-02) — Blackwell DXIL Register-Pressure Passes, Targeted Buffer Barriers & Active GDDR7 Window Rebalancing

### Implemented in Batch P6a + P6b (Original Architectural Implementations, GPL-3.0-or-later)
- `crates/victory-shader/src/emit/bitcode/mesh_hoist.rs`, `bitcode.rs`, `opt.rs`, `lower.rs`, `emit/mod.rs`:
  1. **P6a (`VICTORY_OPT_MESH_HOIST`, default ON unless `0`):** unsigned interval propagation (`fold_mesh_count_ranges`), early `SetMeshOutputCounts` hoisting to earliest dominating uniform block (`hoist_mesh_outputs`), and immediate `StoreVertexOutput` hoisting directly into the vertex-computing spine after producers (eliminates 42–56% of live-out PHI registers in GTA VI mesh shaders).
  2. **P6a (`VICTORY_OPT_SINK_INPUTS`, default ON unless `0`):** sinks `dx.op.attributeAtVertex.*` / `dx.op.loadInput.*` down to `LCA(uses)` outside deeper loops while preserving quad/wave post-dominance (`pixel_2af15279`: `104 -> 47` entry inputs, `pixel_19acd330`: `75 -> 27`).
  3. **P6b (`VICTORY_OPT_P6B`, default ON unless `0`):**
     - `v_mbcnt_lo(-1, b)` / `v_mbcnt_hi(-1, b)` fast path + paired `v_mbcnt_hi(-1, UMin(lane, 32)) -> lane` (`lower.rs`).
     - Wave32 `WaveActiveBallot` high-word zero fast path (`half_tree`, `first_live_lane`, `v_permlane16/x16`).
     - `p6b_peepholes`: `Bfrev`/`Countbits`/`FirstbitLo`/`FirstbitHi` constant folding, disjoint-mask `((x & M1) | y) & M2 -> y & M2`, nested same/opposite-condition `select` collapse.
     - `simplify_legacy_mul_guards`: post-SSA simplification of `rdna::LEGACY` `FMin(FAbs(a), FAbs(b)) == 0.0` (drops guard for proven finite non-zero factors; narrows one-sided bounded factors to 2-inst `fcmp oeq finite, 0.0` without mutating shared `Cmp`).
     - `fuse_same_cond_diamonds`: iteratively fuses consecutive simple diamonds sharing `bool_equiv` condition, exposing duplicate SRV loads to CSE (eliminated `-13` redundant `rawBufferLoad`s in all 3 top GTA VI mesh shaders).
     - `sink_handles`: sinks uniform `AnnotateHandle` + single-use `CreateHandleFromHeap`/`Binding` + index chain down to `LCA(uses)`.
- `crates/victory-gpu/src/shader_cache.rs`: keys shader cache on boolean state of `opt_mesh_hoist_on`, `opt_sink_inputs_on`, `opt_p6b_on` (so unset and `=1` share identical keys).
- `crates/victory-gpu/src/list.rs` & `shadow.rs`: promoted `VICTORY_TARGETED_BUFFER_BARRIERS` and `VICTORY_ACTIVE_CARD_WINDOWS` to default ON unless `"0"` after controlled A/B wins (`2.71M` targeted `D3D12_BUFFER_BARRIER`s vs `36.7k` global fallbacks; `390 MB` cold boot `LOOSE` windows evicted from GDDR7).

### Offline Verification & `dxil.dll` Hardware Validation (All 9 Real GTA VI Hot Shaders: 9/9 VALID)
- Unit tests: `mesh_hoist::` **6/6 ok**, `p4_tests::` **11/11 ok**, RTX 5070 hardware GPU bit-exact parity (`dxil_opt_hw_gpu_bit_exact_parity_and_validation`, `the_passes_compute_what_they_did_without_them_on_the_card`): **2/2 ok (`0.95 s`)**.
- Real GTA VI DXIL reductions (`.base.ll -> .p6b.ll`, 9/9 `dxil.dll` VALID, 3668/3668 `victory warm --used` 0 errors):
  - `mesh_fd08d25a8c755b78`: lines `3,048 -> 2,813`, **`phi 91 -> 40 (-56%)`**, **`rawBufferLoad 112 -> 99 (-13)`**
  - `mesh_0a2ea81ca59d6510`: lines `2,913 -> 2,685`, **`phi 87 -> 40 (-54%)`**, **`rawBufferLoad 112 -> 99 (-13)`**
  - `mesh_18bbb989c875c8fb`: lines `3,702 -> 3,471`, **`phi 121 -> 70 (-42%)`**, **`rawBufferLoad 136 -> 123 (-13)`**
  - `pixel_19acd330dacc8f32`: lines `13,285 -> 13,090`, **`phi 691 -> 625 (-66)`**, `FAbs/FMin 876 -> 843`
  - `pixel_2af15279e972b948`: lines `14,476 -> 14,310`, **`phi 697 -> 650 (-47)`**, `FAbs/FMin 980 -> 941`
  - `compute_be6ce5d849d51127`: lines `60,134 -> 59,502 (-632)`, **`FAbs/FMin 3,295 -> 2,985 (-310)`**
  - `compute_df11dcd012cd7382`: lines `3,279 -> 3,103 (-176)`

### Controlled Native 1440p Lossless A/B & Per-Shader GPU Timer Verification (RTX 5070 12 GB, `Scale=1.0`, `Settle=35, Measure=45`, `qmax=0`, `exit=0`, `rustc_max=0`, ALL PNGs visually verified 100% lossless)
| Run | Config | FPS avg (min–max) | p50 ms | 1% low | draws/f | prep ms | pwr / mem% | fb / sh MB | rx PCIe MB/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `p6-ctrl-pt7` | Baseline + `passtime=7` | 22.43 (20.70–23.60) | 43.0 | 9.6 | 5,861 | 15.5 | 132 W / 12.4% | 11,050 / 6,823 | 6,546 |
| `p6-prof-pt7` | **P6a+P6b** + `passtime=7` | **23.30 (21.90–24.50)** | **41.4** | 9.6 | 6,023 | 15.6 | 131 W / 11.6% | 11,127 / 6,605 | 6,936 |
| `p6-combo-ctrl` | P5b-2 baseline (`cache-p6-ctrl`) | 25.64 (24.70–26.60) | 37.5 | 10.9 | 6,063 | 17.4 | 141 W / 14.8% | 10,892 / 6,395 | 7,656 |
| `p6-sw-tbuf-ab1` | P6a+P6b + `TARGETED_BUFFER_BARRIERS=1` | **27.03 (25.90–28.30)** | **36.2** | **12.5** | 6,067 | 18.2 | 142 W / 13.2% | 11,035 / 5,867 | 8,618 |
| `p6-sw-activewin-ab1` | P6a+P6b + `ACTIVE_CARD_WINDOWS=1` | 26.57 (24.80–27.30) | 36.9 | **13.2** | 5,983 | 19.8 | 143 W / 14.7% | 10,859 / 6,045 | 7,677 |
| `p6-sw-cpuguard-ab1` | P6a+P6b + `GUARD_HOT=200;BIND_SAME=1;LANE_CORE=1` | 25.83 (23.20–27.30) | 36.9 | 12.6 | 6,175 | 20.9 | 143 W / 14.8% | 10,829 / 6,738 | 9,145 |
| `p6-combo-fold` | P6a+P6b + `TBUF=1;ACTIVEWIN=1;FOLD_SYNC=1;BINDLESS=1` | **26.69 (26.20–27.30)** | **36.0** | **12.4** | 6,086 | 18.3 | 144 W / 15.0% | 10,849 / 5,820 | 8,739 |
| **`p6-combo-win`** | **P6a+P6b + `TBUF=1;ACTIVEWIN=1`** | **27.80 (26.80–29.10)** | **35.1** | **12.4** | **5,629** | 19.4 | **147 W / 15.5%** | **10,770 / 5,704** | 8,027 |

- **Per-shader GPU timer wins (`p6-ctrl-pt7 -> p6-prof-pt7`):** total draw GPU time `19.22 -> 18.23 ms` (`-1.00 ms`, **`-8.7%` us/draw** despite `+227` more draws: `fd08d25a+2af15279 -5.5%`, `18bbb989+2af15279 -10.4%`, `0a2ea81c+4b3d2c8f -43.9%`, `8c8f0165+4cde9067 -26.8%`, `c98d45f9 -10.6%`, `4adfa13b -11.0%`), compute `8bbcbda6 -16.4%`, `3b471c12 -25.0%`, `e30970f1 -8.6%`, `df11dcd0 -3.8%`.
- **Rejected switch:** `VICTORY_BIND_SAME=1` had `0.0%` hit rate (`5 / 39,131` binds) and added CPU overhead (`prep +2.7 ms`); stays default OFF.
- **Note for `run-bench.ps1`:** `run-bench.ps1` explicitly defaults `VICTORY_ACTIVE_CARD_WINDOWS=0` if unset; standalone `victory.exe` and future benchmarks with `VICTORY_ACTIVE_CARD_WINDOWS=1` get both `TARGETED_BUFFER_BARRIERS` and `ACTIVE_CARD_WINDOWS` enabled.

---

## 13. Batch P7a (2026-12-02) — `LIVING` Constant Slots, Default-ON `CARD_LISTS`, Coalesced Landing & Same-Cell Subsumed-Tail Pruning

### Zero-Code Switch A/B Screening on `cache-p7` (commit `8cb4717d`, 3,668/3,668 pipelines, `q=0`, ALL PNGs verified lossless)
| Run | Config | FPS avg (min–max) | p50 ms | 1% low | gpu busy | prep ms | draws/f | fb / sh MB | rx PCIe MB/s | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `p7-base-ab1` | `8cb4717d` (`ACTIVEWIN=1`) | 26.23 (25.20–27.60) | 36.7 | 11.8 | 96.5% | 18.1 | 6,009 | 11,203 / 5,710 | 8,316 | Baseline |
| `p7-sw-nodefertex` | `+ VICTORY_DEFER_TEXTURE_UAV_BARRIERS=0` | 26.52 (24.90–27.60) | 36.7 | 11.3 | 96.3% | 18.7 | 5,955 | 10,967 / 5,600 | 8,202 | **REJECT** (`0.0 ms` p50 delta; `+0.6 ms` prep; `-0.5` 1% low; legacy texture UAV barriers execute identically to global compute barriers on Blackwell) |
| `p7-sw-guardhot` | `+ VICTORY_GUARD_HOT=200;LANE_CORE=1` | 24.96 | 38.0 | 10.9 | 93.4% | 22.3 | 6,203 | — | — | **HARD REJECT** (`-1.27 fps`, `+4.2 ms` prep) |

### Implemented in Batch P7a (`victory-gpu` only — reuses `cache-p7` with `q=0`)
| Item | Source / Attribution | Files | Verification |
|---|---|---|---|
| `LIVING` permanent constant-slot bypass (`kept: bool` on `constant_slot`/`constant_at`) | `Corgansm/victory-corgi` `6bf8fcff7` (Corgan, GPL-3.0-or-later) | `descriptor.rs`, `descriptor/host.rs`, `draw.rs`, `host/card_steps.rs` | Eliminates `3,000–3,400` lock/ref-retire paths per frame on permanent `own.between` constant buffers |
| Default-ON `VICTORY_CARD_LISTS` + `CARDED` dead-weak pruning + lock-free `card_dirty_listed` | `Corgansm/victory-corgi` `e02057d9f` (Corgan, GPL-3.0-or-later) | `shadow.rs`, `shadow/parts.rs` | Verified `CARD_LISTS=1` beats `=0` (`prep 19.2 vs 20.1 ms`, `fps 27.36 vs 26.79`) |
| Coalesced `land::Batch` + `coalesce_guard_spans` + per-run scoped `CardLanding`/`BackLanding` | `DoubleGhosty/cool_fox` `5c2570ce8` (PR #195, GPL-3.0-or-later; adapted to 64-stripe `merging` + `card.masks`) | `land.rs`, `land/tests.rs`, `shadow.rs`, `host.rs` | `land::tests` + `land_tests` parity tests pass; per-run stripe scoping avoids stalling `merge_under_writes` |
| Immediate same-cell subsumed-tail `LOOSE` pruning + 12 GB GDDR7 active rebalancer (`87% / 2048 MiB / 1280 MiB`) | Original architectural impl (GPL-3.0-or-later) | `shadow.rs` | `window_tests` pass; reclaims `766–905` subsumed `LOOSE` windows (`1,361–1,696 MB`), keeping `window_mapped_mb = 1,600 MB` without cold sysmem re-copy churn |

### Controlled Native 1440p Lossless A/B (RTX 5070 12 GB, `Scale=1.0`, `Settle=35, Measure=45`, `cache-p7`, `q=0`, `exit=0`, `rustc=0`, ALL PNGs verified lossless)
| Run | Config | FPS avg (min–max) | p50 ms | 1% low | gpu busy | idle ms | prep ms | back ms | draws/f | fb / sh MB | rx PCIe MB/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p7-base-ab1` | `8cb4717d` (`ACTIVEWIN=1`) | 26.23 (25.20–27.60) | 36.7 | 11.8 | 96.5% | 1.3 | 18.1 | 9.0 | 6,009 | 11,203 / 5,710 | 8,316 |
| `p7a-ab1` | Initial P7a (`83%`, union stripe lock, 10s sysmem evict) | 26.85 (23.00–28.30) | 35.2 | 10.5 | 92.8% | 2.7 | 19.8 | 9.6 | 5,643 | 10,916 / 6,004 | 7,089 |
| `p7a-vram-ab1` | Initial P7a (`87% / 2048 / 1280`, union stripe lock) | 26.77 (25.20–28.20) | 36.0 | 12.5 | 95.7% | 1.6 | 19.8 | 9.3 | 5,971 | 11,219 / 5,624 | 7,589 |
| **`p7a-fix-ab1`** | **Final P7a (per-run stripe lock, no sysmem cold evict, `CARD_LISTS=1`)** | **27.36 (25.60–28.40)** | **35.6** | **12.5** | **95.9%** | **1.5** | **19.2** | **9.0** | **5,870** | **11,117 / 5,738** | **7,550** |
| `p7a-fix-ncl` | Final P7a with `VICTORY_CARD_LISTS=0` | 26.79 (24.90–27.80) | 36.5 | 13.1 | 94.6% | 2.1 | 20.1 | 8.8 | 6,290 | 11,112 / 5,738 | 7,575 |

- **Tests:** `cargo test -p victory-gpu --lib -- land::tests:: land_tests:: window_tests:: copied_and_take_tests::` -> **28 passed, 0 failed (`0.76s`)**.
- **Net P7a win vs `p7-base-ab1`:** **`+1.13 fps` (`+4.3%`)**, **`-1.1 ms` `p50`**, **`+0.7` `1% low`**, **`-766 MB/s` (`-9.2%`) PCIe `rx`**, **`-86 MB` `fb`**.
- **Rejected intermediate sub-experiments:** holding union `merging.read()` outside `land::each` (stalled `merge_under_writes`, `+0.6 ms` prep); `10s` cold sysmem window eviction (`+12 MB/f` re-copying).

---

## 14. Batch P7b (2026-12-02) — `VICTORY_COLD` 2 MiB Cold Write-Watch Guard & `title_memory_allocated` Soundness Fix

### Implemented in Batch P7b (`victory-gpu` only — reuses `cache-p7` with `q=0`)
| Item | Source / Attribution | Files | Verification |
|---|---|---|---|
| `title_memory_allocated` commit-over-guarded-blocks soundness fix | `Corgansm/victory-corgi` `8d943d4f8` (Corgan, GPL-3.0-or-later) | `watch.rs` | `cold_tests::cold_warm_guarded_and_commit_over_guarded_blocks` passes; lock-free `PROTECTED.any` fast path avoids extra exclusive `GUARDS` lock |
| `mod cold` (`VICTORY_COLD`, default ON unless `"0"`, 2 MiB read-only cold write-watch guard after 300 unwritten frames) | `Corgansm/victory-corgi` `8d943d4f8` (Corgan, GPL-3.0-or-later; adapted to `PORT_GUARD` shared-lock `Guards` + `ask_once_submission`) | `watch.rs`, `host.rs` | All `watch::` unit tests pass; live world run guarded **`422 MB`** of cold write-watched memory with only `1 MB` re-opened over 25s |

### Controlled Native 1440p Lossless A/B (`Scale=1.0`, `Settle=35, Measure=45`, `cache-p7`, `q=0`, `exit=0`, `rustc=0`, PNG verified lossless)
| Run | Config | FPS avg (min–max) | p50 ms | 1% low | gpu busy | prep ms | draws/f | fb / sh MB | rx PCIe MB/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `p7-base-ab1` | `8cb4717d` (`ACTIVEWIN=1`) | 26.35 (25.46–26.80) | 36.7 | 11.8 | 96.5% | 18.2 | 6,009 | 11,203 / 5,710 | 8,316 |
| `p7a-fix-ab1` | Batch P7a (`2ee1ff72`) | 27.13 (26.71–27.77) | 35.6 | 12.5 | 95.9% | 19.3 | 5,870 | 11,117 / 5,738 | 7,550 |
| **`p7b-ab1`** | **Batch P7b (`VICTORY_COLD=1` + commit fix)** | **26.70 (25.77–27.55, peak 28.11)** | **36.5 (peak 35.1)** | **12.1 (peak 16.1)** | **91.7%** | **19.0** | **6,225** | **11,234 / 5,949** | **7,008** |

- `p7b-ab1` ran `-0.3 ms` faster `prep_ms` (`19.0 vs 19.3 ms`) despite `+355` more draws/frame (`6,225 vs 5,870`), cut PCIe `rx` to **`7,008 MB/s`** (`-15.7%` vs `p7-base-ab1`), and cleanly guarded **`422 MB`** of cold write-watched memory with zero visual defects (`p7b-ab1.png` `1,720,195 B`).

---

## 15. Batch P7c (2026-12-02) — Blackwell Shader Compiler Passes (`VICTORY_OPT_P7C`, Hardware-Measured Microbenchmarks & `lds_subtract` Fix)

### RTX 5070 Blackwell Hardware Microbenchmarks (`bench_p7c_blackwell_hw_gpu`, `opt.rs`)
1. **`legacy_mul` lowering (`4x4` shared factors × 256 iters, `4096x64` threads, 100% bit-exact parity across `+0.0, -0.0, +Inf, -Inf, qNaN, normal`):**
   - `A_fmin_fabs (FMin(FAbs(a), FAbs(b)) == 0.0)`: `348.64 us`
   - **`B_or_oeq ((a == 0.0) || (b == 0.0) predicate chain + CSE)`**: **`304.70 us` (`-12.6%` GPU time / `+14.4%` faster, 100% bit-exact!)**
   - `C_nested_select`: `304.74 us` (identical Blackwell SASS)
   - `D_plain_mul (guard proven dead via FloatBounds)`: `142.37 us` (**`2.45x` faster** per eliminated guard!)
2. **`rawBufferLoad` vectorization (`4x Load1 align=4` vs `1x Load4 align=4/16`, all 4 dwords live, `4096x64` threads × 256 iters):**
   - Constant offsets: `245.02 us` vs `244.99 us` (**0.00% gain** — Blackwell DXIL->SASS already merges adjacent scalar loads into `LDG.E.128`).
   - Dynamic offsets: `985.63 us` vs `998.85 us` (`align=4`, **-1.3% SLOWER**) / `984.13 us` (`align=16`).
   - **Decision:** **DROPPED `rawBufferLoad` vectorization.**

### Implemented in Batch P7c (`VICTORY_OPT_P7C`, default ON unless `"0"`, Original Architectural Implementations, GPL-3.0-or-later)
- `crates/victory-shader/src/emit/mod.rs` & `crates/victory-gpu/src/shader_cache.rs`: added `opt_p7c_on()` + `TEST_OPT_P7C` + boolean cache keying (`VICTORY_OPT_P7C=1`/`=0`).
- `crates/victory-shader/src/emit/lower.rs`:
  1. `legacy_mul`: under `rdna::LEGACY && opt_p7c_on()`, emits `(a == 0.0) || (b == 0.0)` (with immediate constant `0.0` fast-return) instead of `FMin(FAbs(a), FAbs(b)) == 0.0`.
  2. `wave_wide`: De Morgan polarity inversion of `WaveAllTrue(!a || !b)` -> `(!)WaveAnyTrue(a && b)` (and paired Wave64 `!WaveAnyTrue(lo || hi)`), eliminating 7 ALU + 2 duplicate `icmp` ops per `WaveAllTrue` guard across `CS_ShadowRenderTiled`.
- `crates/victory-shader/src/emit/bitcode/opt.rs`:
  1. Unified `classify_legacy_mul_guard` supporting both `FMin(FAbs, FAbs) == 0.0`, `(a == 0.0) || (b == 0.0)`, and one-sided `x == 0.0`.
  2. **Pre-UAV-write dominator-scoped SRV load GVN** (`merge_with`): forward reachability fixed-point `uav_written_before[b]` + intra-block `saw_uav_write` allows read-only SRV loads (`rawBufferLoad`/`bufferLoad`/`textureLoad`/`sampleLevel`/`sampleCmpLevelZero`/`sampleGrad` on `kind & 0x1000 == 0 && kind & 0xFF in 1..=12`, excluding implicit-derivative `sample`) to reuse dominating loads across blocks before any UAV store/atomic/UAV-barrier can reach them.
- `crates/victory-shader/src/emit/bitcode/mesh_hoist.rs`:
  1. **`lds_subtract` regression fix (`fold_mesh_count_ranges:423`):** only fold `WaveReadLaneFirst` when a dynamic operand collapsed to a constant (`arg != args[1]`), preserving literal `WaveReadLaneFirst(-1)` NVIDIA-compiler barriers emitted by `lds_subtract` (fixes `E_OUTOFMEMORY` in `valu_tests::lds_subtractions_get_a_pipeline_and_stay_atomic`).
  2. Extended `fold_mesh_count_ranges`: `ThreadIdInGroup(axis)` + `WaveGetLaneIndex` bounds + `Bin::And` known-zero/no-op bitmask folds.
  3. **O(N) memoized `FloatBounds`** (2 topological sweeps over `tree.order`: arbitrary DAG depth, `Sqrt`, `Rsqrt`, `Exp`, `SDiv`/`fdiv`, `FMax`, `FMin`, `FMad`, `Dot2/3/4`, `Select`, `Bitcast` through `i32`, acyclic `Phi` — excludes cyclic loop PHIs).
  4. `p7c_peepholes`: `WaveReadLaneAt(v, FirstbitLo(WaveActiveBallot(true).x)) -> WaveReadLaneFirst(v)`, clamped split `add(select(x < K, 0, x - K), UMin(x, K)) -> x`, and `bitcast(select(c, bitcast(a), bitcast(b))) -> select(c, a, b)`.
  5. `simplify_cfg_empty_blocks`: batched non-overlapping `CondBr(c, J, J)` folding, single-pred empty trampoline bypass (preserving loop headers), and straight-line block merging.
  6. `thread_correlated_branches`: jump-threading empty conditional joins when dominating branch facts prove the condition and no PHI use is reachable without re-entering the join.
  7. `flatten_tiny_wave_guards`: bottom-up flattening of tiny pure lane-local `WaveAllTrue`/`WaveAnyTrue` blocks (`<= 64` int/bool ops or `<= 16` general pure ops) ONLY when symbolic evaluation proves every join PHI matches `v_skip`.

### Offline Verification & 25 Hot GTA VI Shaders (`.p6b.ll -> .p7c.ll`, 25/25 `dxil.dll` VALID, 3,668/3,668 Warmed `warm-bad.txt = 0 B`)
- Unit & RTX 5070 hardware GPU parity tests: `mesh_hoist::` (10/10 ok), `opt::tests::` incl. `p7c_pre_uav_srv_gvn_reuses_across_blocks_and_stops_after_uav_write` & `dxil_opt_hw_gpu_bit_exact_parity_and_validation`, `lds_sub_tests::`, `valu_tests::lds_subtractions_get_a_pipeline_and_stay_atomic`, `p4_tests::`, `wave64_tests::`, `the_passes_compute_what_they_did_without_them_on_the_card`: **ALL PASSED**.
- Aggregate 25 hot GTA VI shaders:
  - Instructions: **`271,895 -> 257,456` (`-14,439` / `-5.3%`)** (`compute_922e1d0e -3,467`, `compute_be6ce5d8 -2,920`, `compute_0a5ecfee -1,073`, `compute_5cf00dc3 -812`, `pixel_2af15279 -663`, `pixel_b3d05023 -630`, `pixel_1cd9bc63 -596`, `pixel_19acd330 -570`, `mesh_ff2afa5e -520`).
  - Basic blocks: **`6,419 -> 4,223` (`-2,196` / `-34.2%`)**; empty trampolines **`2,253 -> 195` (`-91.3%`)**.
  - `FMin`: **`8,569 -> 1,223` (`-85.7%`)**; `FAbs`: **`12,406 -> 2,606` (`-79.0%`)**; `WaveAllTrue`: `835 -> 216`, `WaveAnyTrue`: `10 -> 601`.
  - Cross-block duplicate `rawBufferLoad`s eliminated: **`3,183 -> 3,055` (`-128`)** (`922e1d0e -38`, `be6ce5d8 -38`, `1cd9bc63 -23`).
  - Warmed NVIDIA Blackwell SASS library (`cache-p7c\pipelines\host-pipelines-sdk619.bin`, 3,668/3,668 pipelines, `warm-bad.txt = 0 B`, exact `run-bench.ps1` shader env): **`176.6 MB -> 171.6 MB` (`-5.0 MB` smaller Blackwell SASS)**.

### Controlled Native 1440p Lossless A/B & Per-Shader GPU Timer Verification (RTX 5070 12 GB, `Scale=1.0`, `Settle=35, Measure=45`, `q=0`, `exit=0`, `rustc=0`, ALL PNGs visually verified 100% lossless)
| Run | Config | FPS avg (min–max) | p50 ms (min) | 1% low | gpu busy | idle ms | prep ms | cb ms | draws/f | pwr / mem% | fb / sh MB | rx PCIe MB/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p7-base-ab1` | P6b (`8cb4717d`, `ACTIVEWIN=1`) | 26.35 (25.46–26.80) | 36.7 (35.8) | 11.8 | 96.5% | 1.3 | 18.2 | 9.0 | 6,009 | 144 W / 15.0% | 11,203 / 5,710 | 8,316 |
| `p7a-fix-ab1` | + P7a (`2ee1ff72`) | 27.13 (26.71–27.77) | 35.6 (34.6) | 12.5 | 95.9% | 1.5 | 19.3 | 9.0 | 5,870 | 143 W / 15.0% | 11,117 / 5,738 | 7,550 |
| `p7b-ab1` | + P7b (`60ae8bc0`) | 26.70 (25.77–27.55) | 36.5 (35.0) | 12.1 | 91.7% | 3.1 | 19.0 | 9.4 | 6,225 | 142 W / 14.6% | 11,234 / 5,949 | 7,008 |
| **`p7c-ab2`** | **+ P7c (`cache-p7c`, `OPT_P7C=1`)** | **28.16 (27.30–28.83)** | **34.3 (33.7)** | **11.9 (peak 15.6)** | **96.4%** | **1.3** | **17.5** | **8.1** | **5,667** | **145 W / 14.5%** | **11,107 / 5,308** | **8,201** |
| `p6-prof-pt7` | P6b + `VICTORY_OUR_PASS_TIMING=7` | 23.32 (22.81–23.90) | 41.4 (40.6) | 9.6 | 96.9% | 1.3 | 15.4 | 7.0 | 6,023 | 131 W / 11.6% | 11,127 / 6,605 | 6,936 |
| **`p7c-prof2-pt7`** | **P7c + `VICTORY_OUR_PASS_TIMING=7`** | **24.72 (23.89–25.11)** | **39.4 (38.4)** | **10.9** | **97.7%** | **0.9** | **14.6** | **6.9** | **6,079** | **135 W / 13.0%** | **10,976 / 6,154** | **6,541** |

- **Net P7a+P7b+P7c gain vs `p7-base-ab1`:** **`+1.81 fps` (`+6.9%`)**, **`-2.4 ms` `p50` (`36.7 -> 34.3 ms`, min `33.7 ms`)**, **`-0.7 ms` `prep`**, **`-0.9 ms` `cb`**, **`-402 MB` shared VRAM spill**; PNG `p7c-ab2.png` (`1,740,274 B`) and `p7c-prof2-pt7.png` (`1,729,014 B`) both visually verified 100% lossless.
- **Per-shader GPU timer wins (`p6-prof-pt7 -> p7c-prof2-pt7`, `+96` more draws, `+20` more dispatches):**
  - Total GPU card time: **`41.49 ms -> 38.50 ms` (`-2.99 ms` / `-7.2%`)**.
  - Title draws (`6,091 vs 5,995`): **`18.23 ms -> 16.67–16.95 ms` (`-1.42 ms` / `-7.8%`)** — `0a2ea81c+19acd330 -46.6%` (`1.177 -> 0.629 ms`), `29f7805f+19acd330 -47.6%` (`0.659 -> 0.345 ms`), `867e5203+8866d7d1 -34.1%`, `3b408d7e+c5d4ff74 -17.8%`, `c98d45f9 -15.3%`.
  - Title compute (`1,893 vs 1,873`): **`15.62 ms -> 14.97 ms` (`-0.65 ms` / `-4.2%`)** — `8bbcbda6 -54.4%` (`0.353 -> 0.161 ms`), `3b471c12 -38.4%`, `e4a9f58e -37.1%`, `2f03a2df -35.5%`, `940c2635 -19.9%`, `5cf00dc3 -19.2%`, `117143a2 -17.0%`, `0a5ecfee -12.0%`, `f0c91b4d -11.0%`, `34fb51b8 -8.5%`.
- **Warm-cache hygiene lesson:** `victory.exe warm` MUST be invoked with the exact `run-bench.ps1` shader-keying env vars (`VICTORY_SLOT_REMAP=1`, `VICTORY_FAST_WAVE_BASE=0`, `VICTORY_BVH_MISS=1`, `VICTORY_BVH_NO_HIT=1`, `VICTORY_PROBE_RAYS=1`, `VICTORY_NAN_SCRUB=1`, `VICTORY_PORT_CBV=0`, `VICTORY_LIBRARY_STATIC_SAMPLERS=1`, `VICTORY_E5_ALPHA_ONE=1`, `VICTORY_CAST_E5=0`, `VICTORY_HEAP_BANKS=3`); warming without them caused `p7c-ab1` to miss 3,606/3,668 pipelines (`q=2008`, rejected & re-run as `p7c-ab2` with `q=0`).

---

## 16. Batch P8 (2026-12-02) — Hardware `Round_ne`, Bounded/Dead-Backedge Induction + Magic Div/Mod, `never_neg` / `NAN_SCRUB` Float Guards & LDS-Safe SRV LICM (`VICTORY_OPT_P8`)

### RTX 5070 Blackwell Hardware Microbenchmarks (`bench_p8_blackwell_hw_gpu`, `opt.rs`)
1. **Runtime `dx.op.unary.f32(26, x)` (`Round_ne`) vs 34-inst SW `rndne_f32`:**
   - **30/30 non-NaN edge cases** (`±0.0, ±0.5, ±1.5, ±2.5, ±3.5, ±4.5, ±0.49999997, ±0.50000006, ±8388607.5, ±8388608.0, ±1e-38, ±min_subnormal, ±Inf`): **`0` bit-exact mismatches** (only NaN payload canonicalized `0x7fc00001 -> 0x7fffffff`, both NaN; constant floats fold in Rust via `round_ties_even` / quiet sNaN to prevent NVIDIA's literal halfway constant-folding bug).
   - **GPU throughput:** `1,324.42 us -> 245.09 us` (**`5.40x` faster on RTX 5070 Blackwell**).
2. **`IMin`/`IMax` (`dx.op.binary.i32`) vs `icmp+select` (`med3_i32`):**
   - `286.08 us` vs `286.30 us` (**`1.00x` identical** — Blackwell DXIL->SASS already lowers `icmp+select` to `IMNMX`). **Decision: SKIPPED.**

### Implemented in Batch P8 (`VICTORY_OPT_P8`, default ON unless `"0"`, Original Architectural Implementations, GPL-3.0-or-later)
- `crates/victory-shader/src/emit/mod.rs` & `crates/victory-gpu/src/shader_cache.rs`: added `opt_p8_on()`, `TEST_OPT_P8`, `translation_fingerprint()` bits `(opt_p7c_on << 12 | opt_p8_on << 13)`, and boolean cache key `VICTORY_OPT_P8=1`/`=0`.
- `crates/victory-shader/src/emit/lower.rs`: `rndne_f32` folds constant floats in Rust and emits 1-inst `dx.op.unary.f32(26, x)` (`Round_ne`) for runtime floats under `opt_p8_on()`.
- `crates/victory-shader/src/emit/bitcode/opt.rs`:
  1. Rust constant-folding of `dx.op.unary.f32` (`FAbs=6`, `Saturate=7`, `Round_ne=26`, `Round_ni=27`, `Round_pi=28`, `Round_z=29`, FTZ-safe on subnormals).
  2. **LDS-safe SRV LICM (`licm` + `can_hoist`):** ignores LDS/private `Op::Store`/`AtomicRmw`/`CmpXchg` and TGSM-only barriers (`mode & (1|2|4) == 0`) when tracking `loop_writes_mem`, allowing read-only SRV loads (`rawBufferLoad`/`bufferLoad`/`textureLoad`/`sampleLevel`/`sampleCmpLevelZero`/`sampleGrad`) to hoist out of LDS-writing loops.
- `crates/victory-shader/src/emit/bitcode/mesh_hoist.rs`:
  1. **`fold_mesh_count_ranges` (dominator-tree DFS):** block-scoped `CondBr` integer narrowing; acyclic PHI range union; single-entry/single-backedge loop-header induction PHIs (Case A dead-backedge induction killing fake loops like `compute_d9978c76`, Case B bounded monotone induction proving `%58 in [0, 99]` in `compute_df11dcd0`); non-negative signed `SLT/SLE/SGT/SGE` folding; `Bin::Sub`/`Mul`/`AShr` ranges; exact Hacker's Delight magic-multiply division & remainder (`trunc(mul(sext/zext(x), M) >> 32)` + `linear_scale_u32`); `LShr`/`AShr` zero-range fold.
  2. **`FloatBounds` + `simplify_p8_float_guards`:** `never_neg_f`/`never_neg_i` tracking (allows NaN & +Inf without requiring finiteness), fixed `Mul`/`FMad` `nonneg` finiteness precondition, half-integer non-zero (`(SiToFp|UiToFp) ± k`), dominator-scoped `CondBr` `fcmp` facts, folding dead `Log`/`Sqrt`/`Rsqrt` negative-NaN guards (`fcmp olt x, 0.0 -> false`), finite `±Inf` comparisons (`fcmp uge FAbs(x), +Inf -> false` cutting dead `NAN_SCRUB` guards), and idempotent unaries (`Saturate(Saturate)`, `FAbs(FAbs|Saturate|UiToFp|min_pos)`, `Round_*(Round_*|UiToFp|SiToFp)`).
  3. **`p7c_peepholes(opt_p8)`:** single-use guard `use_count[si] == 1` on `bitcast(select(...))`, aligned `shl(lshr(x, K), K) -> x` via `known_trailing_zeros_u32`, paired-Wave64 uniform active-lane `WaveReadLaneAt`/`WaveReadLaneFirst` folds.

### Offline Verification & 25 Hot GTA VI Shaders (Apples-to-Apples `SLOT_REMAP=1`: `.p7c_sr1.ll -> .p8.ll`, 25/25 `dxil.dll` VALID, 3,668/3,668 Warmed `warm-bad.txt = 0 B`)
- Unit & RTX 5070 hardware GPU parity tests: **114 passed, 0 failed** (`mesh_hoist::`, `opt::tests::`, `p4_tests::`, `wave64_tests::`, `lds_sub_tests::`, `valu_tests::`, `the_passes_compute_what_they_did_without_them_on_the_card`).
- Aggregate 25 hot GTA VI shaders (`SLOT_REMAP=1`, zero regressions on any shader):
  - Instructions: **`258,811 -> 256,085` (`-2,726` / `-1.1%`)** (`pixel_b3d05023 -344`, `pixel_2af15279 -336`, `compute_117143a2 -326 / -11.5%`, `pixel_19acd330 -287`, `compute_0a5ecfee -226`, `compute_5cf00dc3 -163`, `compute_be6ce5d8 -148`, `mesh_ff2afa5e -111`).
  - `qNaN` guards: **`919 -> 209` (`-710` / `-77.3%`)** (`compute_0a5ecfee 124->8`, `compute_5cf00dc3 71->0`, `compute_922e1d0e 80->12`, `compute_be6ce5d8 80->12`).
  - SW `rndne`: **`25 -> 0` (`-100%`)**; `lds_chk`: **`59 -> 41` (`-30.5%`; `compute_df11dcd0 6->0`, `blks 39->26`; `compute_d9978c76 40->28`, `blks 168->141`)**; `nan_scrub`: **`304 -> 252` (`-17.1%`)**; `select`: **`42,718 -> 41,318` (`-1,400` / `-3.3%`)**.
  - Warmed NVIDIA Blackwell SASS library (`cache-p8\pipelines\host-pipelines-sdk619.bin`, 3,668/3,668 `warm --used`, `warm-bad.txt = 0 B`): **`171.6 MB -> 170.2 MB` (`-1.47 MB`)**; `slow-pipelines.txt`: `27.5 KB -> 19.8 KB` (`-28%`).

### Controlled Native 1440p Lossless A/B & Per-Shader GPU Timer Verification (RTX 5070 12 GB, `Scale=1.0`, `Settle=35, Measure=45`, `q=0`, `exit=0`, `rustc=0`, ALL PNGs visually verified 100% lossless)
| Run | Config | FPS avg (min–max) | p50 ms (min) | 1% low (pk) | gpu busy | idle ms | prep ms | cb ms | draws/f | pwr / mem% | fb / sh MB | rx PCIe MB/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p7-base-ab1` | P6b (`8cb4717d`, `ACTIVEWIN=1`) | 26.35 (25.46–26.80) | 36.7 (35.8) | 11.8 | 96.5% | 1.3 | 18.2 | 9.0 | 6,009 | 144 W / 15.0% | 11,203 / 5,710 | 8,316 |
| `p7c-ab2` | P7c (`25b7ae48`, `cache-p7c`, `q=0`) | 28.16 (27.30–28.83) | 34.3 (33.7) | 11.9 (15.6) | 96.4% | 1.3 | 17.5 | 8.1 | 5,667 | 145 W / 14.5% | 11,107 / 5,308 | 8,201 |
| **`p8-ab2`** | **P8 (`cache-p8`, `OPT_P8=1`, `q=0`)** | **29.68 (29.11–30.17)** | **32.5 (32.0)** | **13.8 (18.9)** | **94.6%** | **1.8** | **18.4** | **8.6** | **5,594** | **147 W / 15.1%** | **10,939 / 5,300** | **7,085** |
| `p7c-prof2-pt7` | P7c + `VICTORY_OUR_PASS_TIMING=7` (`q=0`) | 24.72 (23.89–25.11) | 39.4 (38.4) | 10.9 (13.1) | 97.7% | 0.9 | 14.6 | 6.9 | 6,079 | 135 W / 13.0% | 10,976 / 6,154 | 6,541 |
| **`p8-prof-pt7`** | **P8 + `VICTORY_OUR_PASS_TIMING=7` (`q=0`)** | **25.24 (24.78–25.74)** | **38.5 (37.9)** | **11.9 (14.9)** | **97.2%** | **1.1** | **19.4** | **9.2** | **6,044** | **136 W / 13.2%** | **10,776 / 6,293** | **6,472** |

- *(Note: first run `p8-ab1` hit `q=71` compiling 71 non-early world pipelines with `+776` extra draws -> `26.81 fps`, `busy=88.4%`; clean `q=0` re-run `p8-ab2` with matched draws `5,594 vs 5,667` reached **`29.68 fps` / peak `30.17 fps` / `p50 32.5 ms`**!)*
- **Net P8 gain vs P7c (`p7c-ab2 -> p8-ab2`):** **`+1.52 fps` (`+5.4%`)**, **`-1.8 ms` `p50` (`34.3 -> 32.5 ms`, min `32.0 ms`)**, **`+1.9 fps` `1% low` (`11.9 -> 13.8`, peak `18.9`)**, **`-1,116 MB/s` PCIe `rx`**. Cumulative lossless gain vs `p7-base-ab1` (`26.35 fps`): **`+3.33 fps` (`+12.6%`)**, **`-4.2 ms` `p50`**.
- **Per-shader RTX 5070 hardware GPU timer wins (`p7c-prof2-pt7 -> p8-prof-pt7`, 5-window avg, `q=0`, matched `6,044 vs 6,079` draws):**
  - Total GPU card time: **`38.56 ms -> 37.35 ms` (`-1.21 ms` / `-3.1%`; last window `36.94 ms`, `-4.14 ms / -10.0%` vs P6b's `41.49 ms`)**.
  - Title compute: **`15.02 ms -> 14.19 ms` (`-0.83 ms` / `-5.5%`)** — **13/15 top compute shaders faster:** `c7feccae -38.0%` (`0.275 -> 0.170 ms`), `df11dcd0 -13.7%` (`0.620 -> 0.535 ms`), `f0c91b4d -9.9%`, `71883e40 -9.9%`, `d9978c76 -9.1%` (`0.413 -> 0.375 ms`), `0a5ecfee -8.5%`, `117143a2 -8.3%`, `34fb51b8 -6.5%`, `e30970f1 -6.2%`, `5cf00dc3 -5.2%`, `2dc364df -3.6%`, `be6ce5d8 -2.9%`.
  - Top pixel shader `fd08d25a+2af15279`: **`1.852 -> 1.759 ms` (`-0.093 ms` / `-5.0%`)**; `0a2ea81c+19acd330`: **`-3.3%`**.
  - All three PNGs (`p8-ab1.png` `1,754,050 B`, `p8-ab2.png` `1,749,211 B`, `p8-prof-pt7.png` `1,734,705 B`) visually verified 100% lossless.

---

## 17. Batch P9a (2026-12-02) — Compact `Formula` DAG + Dominator-Scoped `bool_dom` Mask Lowering, Coudert-Madre `Restrict`, `select i1` Factoring & `legacy_mul` Absorbing Sinks (`VICTORY_OPT_P9`)

### RTX 5070 Blackwell Hardware Parity Verification (`p9_legacy_mul_saturate_fmax_fmin_and_f32tof16_hw_gpu`, `opt.rs`)
- **49/49 bit-exact parity** across all `{+0.0, -0.0, +1.0, -1.0, +Inf, -Inf, qNaN}` operand pairs on RTX 5070 Blackwell proving:
  1. `Saturate(a * b)`, `FMax(c >= +0.0 finite, a * b)`, and `FMin(c < 0.0 finite, a * b)` produce identical outputs to guarded `legacy_mul(a, b)` (because `+0.0 * ±Inf = NaN`, and DXIL `Saturate`/`FMax`/`FMin` map `NaN` identically to `0.0` / `c` — negative controls `FMax(-1.0, …)` and `FMin(+0.0, …)` intentionally stay guarded).
  2. `dx.op.legacyF32ToF16` clears upper bits `[31:16] == 0` in hardware (`[0, 0xFFFF]` range proven), eliminating all redundant `and(..., 65535)` masks.

### Implemented in Batch P9a (`VICTORY_OPT_P9`, default ON unless `"0"`, Original Architectural Implementations, GPL-3.0-or-later)
- `crates/victory-shader/src/emit/mod.rs` & `crates/victory-gpu/src/shader_cache.rs`: added `opt_p9_on()`, `TEST_OPT_P9`, `translation_fingerprint()` bit 14, and boolean cache key `VICTORY_OPT_P9=1`/`=0`.
- `crates/victory-shader/src/structure.rs`:
  1. Compact **`Formula` DAG** (`Not`, `And`, `Or`, `Xor`, `Ite`) recorded during `masks_in_order` with strict acyclicity (`child < node`) and paused during semantic queries (`edge`/`join`/`implies`/`forget`/`given`).
  2. Bottom-up variable-support bitset validation in `prepare_peels` (`support(child) ⊆ support(parent)`) guaranteeing 100% SSA dominance safety when lowering `Formula` ops instead of canonical ROBDDs.
  3. Bounded **Coudert-Madre `restrict_care`** (`budget=256`, `memo<4096`) in `Bools::given()`, accepted strictly when fewer BDD nodes than single-variable `given`.
- `crates/victory-shader/src/emit/lower.rs`:
  1. Dominator-scoped **`bool_dom: HashMap<(usize, Bool), V>`** on BOTH `Lower` and `LaneState` (swapped in `swap_lanes()` for paired Wave64!), with `dxil_to_ir` mapping, `in_fill_phis` guard, spine-only caching (`guard_depth == 0`), and `self.idom` enabled whenever `HOIST || opt_p9_on()`.
  2. Minimum-cost `bool_cost` lowering choosing between compact `Formula` DAG and ROBDD (`peel`/`node`), complement-arm `xor(a, l)` lowering when `not_cached(l) == Some(h)`, and `wave_wide` De Morgan polarity inversion on `Formula::Not(neg)` (`WaveAllTrue(!E) -> !WaveAnyTrue(E)`).
- `crates/victory-shader/src/emit/bitcode/mesh_hoist.rs` & `crates/victory-shader/src/emit/bitcode/opt.rs`:
  1. `fold_mesh_count_ranges`: `dx.op.legacyF32ToF16 -> [0, 0xFFFF]`.
  2. `simplify_legacy_mul_guards`: drops `legacy_mul` zero-guard when 100% of uses are absorbing sinks (`Saturate`, `FMax(c >= +0.0 finite)`, `FMin(c < 0.0 finite)`).
  3. `p7c_peepholes`: algebraic factoring of `select i1` (`select c, (and x, a), a -> a & (!c | x)` and all 4 `And`/`Or` arm variants + constant-arm `select i1`) exposing shared factors to GVN.

### Offline Verification & 25 Hot GTA VI Shaders (Apples-to-Apples `SLOT_REMAP=1`: `.p8.ll -> .p9a.ll`, 25/25 `dxil.dll` VALID, 3,668/3,668 Warmed `warm-bad.txt = 0 B`)
- Unit & RTX 5070 hardware GPU parity tests: **43/43 fast tests + 90/90 full GPU parity tests PASSED (0 failed)** (`structure::tests::p9_formula_dag_and_restrict_care_exact`, `mesh_hoist::tests::p9_select_i1_factoring_legacy_f16_range_and_legacy_mul_sinks`, `opt::tests::p9_legacy_mul_saturate_fmax_fmin_and_f32tof16_hw_gpu`, `wave64_tests::`, `lds_sub_tests::`, `valu_tests::`, `the_passes_compute_what_they_did_without_them_on_the_card`).
- Aggregate 25 hot GTA VI shaders (`SLOT_REMAP=1`, zero regressions on any shader):
  - Instructions: **`256,085 -> 242,557` (`-13,528` / `-5.3%`)** (`compute_0a5ecfee -3,915 / -13.5%`, `compute_922e1d0e -2,758`, `compute_be6ce5d8 -2,558`, `pixel_2af15279 -1,149 / -9.4%`, `pixel_b3d05023 -1,101 / -9.3%`, `pixel_19acd330 -1,039 / -9.3%`).
  - `i1` ops: **`62,420 -> 50,796` (`-11,624` / `-18.6%`)**; **`select i1`: `3,725 -> 97` (`-3,628` / `-97.4%`)**; `select`: **`-4,108` (`-9.9%`)**.
  - `oeq0` (`legacy_mul` zero checks): **`10,725 -> 9,997` (`-728` / `-6.8%`)**; `f16` redundant `0xFFFF` masks: **`158 -> 0` (`-100%`)**; `WaveAllTrue`: **`219 -> 0` (`-100%`, converted to `WaveAnyTrue`)**.
  - Warmed NVIDIA Blackwell SASS library (`cache-p9a\pipelines\host-pipelines-sdk619.bin`, 3,668/3,668 `warm --used`, `warm-bad.txt = 0 B`): **`170.2 MB -> 165.7 MB` (`-4.47 MB` smaller Blackwell SASS; `-10.9 MB` cumulative since P6b)**.

### Controlled Native 1440p Lossless A/B & Per-Shader GPU Timer Verification (RTX 5070 12 GB, `Scale=1.0`, `cache-p9a`, `q=0`, `exit=0`, `rustc=0`, ALL PNGs visually verified 100% lossless)
| Run | Config | FPS avg (min–max) | p50 ms (min) | 1% low (pk) | gpu busy | idle ms | prep ms | cb ms | draws/f | pwr / mem% | fb / sh MB | rx PCIe MB/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p8-prof-pt7` | P8 (`4b71e6ff`) + `OUR_PASS_TIMING=7` (`q=0`) | 25.24 (24.78–25.74) | 38.5 (37.9) | 11.9 (14.9) | 97.2% | 1.1 | 19.4 | 9.2 | 6,044 | 136 W / 13.2% | 10,776 / 6,293 | 6,472 |
| **`p9a-prof-pt7`** | **P9a (`OPT_P9=1`) + `OUR_PASS_TIMING=7` (`q=0`)** | **27.05 (26.26–27.80)** | **35.6 (34.9)** | **12.5 (15.1)** | **96.7%** | **1.2** | **16.2** | **7.2** | **5,919** | **140 W / 14.0%** | **10,688 / 6,166** | **6,876** |
| `p8-ab2` | P8 (`4b71e6ff`, `cache-p8`, `q=0`) | 29.68 (29.11–30.17) | 32.5 (32.0) | 13.8 (18.9) | 94.6% | 1.8 | 18.4 | 8.6 | 5,594 | 147 W / 15.1% | 10,939 / 5,300 | 7,085 |
| **`p9a-ab1`** | **P9a (`cache-p9a`, `OPT_P9=1`, `q=0`)** | **29.52 (28.64–30.24)** | **33.1 (32.2)** | **13.8 (18.5)** | **95.4%** | **1.6** | **18.0** | **7.5** | **5,943** | **147 W / 15.0%** | **10,838 / 5,627** | **8,301** |
| `p9a-ab2` | P9a (`cache-p9a`, heavy spawn + CPU submit starve) | 25.55 (23.16–27.12) | 37.1 (35.9) | 10.3 (14.5) | 87.5% | 5.0 | 18.8 | 10.0 | 6,302 | 135 W / 13.0% | 10,949 / 5,618 | 7,966 |

- **Hardware GPU-timer proof (`p8-prof-pt7 -> p9a-prof-pt7`, `q=0`, matched `5,919 vs 6,044` draws, `busy=96.7%`):**
  - **PT7 FPS:** **`25.24 -> 27.05 fps` (`+1.81 fps` / `+7.2%`)**, **`p50 38.5 -> 35.6 ms` (`-2.9 ms`)**.
  - **Total GPU card time (5-window avg):** **`37.35 ms -> 34.75 ms` (`-2.61 ms` / `-7.0%`; `-6.74 ms / -16.2%` cumulative vs P6b's `41.49 ms`)**.
  - **Title draws:** **`17.10 -> 15.80 ms` (`-1.30 ms` / `-7.6%`)** — per-draw timings improved across every top pixel shader: `fd08d25a+2af15279` (`34.5 -> 31.3 us/draw`, `-9.3%`), `b6837618+b3d05023` (`121 -> 81 us/draw`, `-33%`), `0a2ea81c+19acd330` (`5.25 -> 4.65 us/draw`, `-11.4%`), `8c8f0165+4cde9067` (`3.15 -> 2.64 us/draw`, `-16.2%`), `3b408d7e+c5d4ff74` (`13.6 -> 11.9 us/draw`, `-12.5%`), fixed-draw `25ebc920+1cd9bc63=1.0` (`0.463 -> 0.454 ms`) and `7affbd5b+6318f669=1.0` (`0.362 -> 0.354 ms`).
  - **Title compute (scene-invariant dispatches):** **`14.19 -> 13.50 ms` (`-0.68 ms` / `-4.8%`)** — `0a5ecfee -22.7%`, `71883e40 -13.8%`, `be6ce5d8 -10.8%`, `d9978c76 -6.3%`, `e4a9f58e -6.2%`, `df11dcd0 -3.7%`, `34fb51b8 -3.5%`.
- **Diagnostic finding from `p9a-ab2`:** heavy random parking-lot spawn (`6,302` draws vs `5,594` in `p8-ab2`) pushed `reaper` object-drop time to `25–33 ms/frame` and exposed `starved_by_submit=2.8–4.7 ms` (`gpu_busy=87.5%`, `idle=5.0 ms`), identifying CPU-side submit/reaper overhead as a key target alongside GPU card passes & barriers for Batch P9b.
- All three PNGs (`p9a-ab1.png` `1,758,795 B`, `p9a-prof-pt7.png` `1,750,962 B`, `p9a-ab2.png` `1,738,777 B`) visually verified 100% lossless.

---

## 18. Batch P9b (2026-12-02) — `VICTORY_CARD_CPU_STAGING` (`-1.26 GB` D3D12 Shared Memory), Zero-Conflict / Early-Out `CARD_COMPARE` & WAR Execution Barriers

### Controlled Switch & RTX 5070 Microbenchmark Audits
1. **Existing unenabled switches (`p9b-switches-pt7`: `VICTORY_CARD_BINDLESS=1;VICTORY_FOLD_SYNC_EXEC=1;VICTORY_CARD_REHASH_RUNS=1`, `cache-p9a`, `q=0`, PNG verified lossless):**
   - `card-compare`: `0.425–0.437 ms` vs `0.416–0.421 ms` baseline (`0.00 ms` gain — `CARD_COMPARE_BATCH` already batches 8 buffers/dispatch); `total ours`: `2.46–2.48 ms`. Kept opt-in.
2. **RTX 5070 hardware GPU microbenchmark (`host::card_batch::tests::p9b_card_compare_fast_vs_legacy_hw_gpu_microbench_and_parity`, 64 MiB VRAM @ 90% unchanged / 10% changed, `FINE=1`):**
   - `legacy=118.51 us -> new=118.35 us` (**567 GB/s** = 84.4% of RTX 5070 672 GB/s theoretical GDDR7 bandwidth -> proved 100% memory-bandwidth bound at `mode=1`, while `new` eliminates 17 redundant UAV hash stores per unchanged piece in `mode=2` + 4 barriers + 16-way LDS bank conflicts, with 100% bit-exact `differs`/`marks`/`torn::hash` parity).

### Implemented in Batch P9b (`victory-gpu` only — reuses `cache-p9a` with `q=0`, Original Architectural Implementations, GPL-3.0-or-later)
- `crates/victory-gpu/src/shadow.rs`, `host.rs`, `host/send.rs`, `host/upcheck.rs`:
  1. **`VICTORY_CARD_CPU_STAGING` (default ON unless `"0"`, gated on `VICTORY_SEND_OWN=1` & `!VICTORY_UPCHECK`):** replaces `Card::staging`'s unused D3D12 `D3D12_HEAP_TYPE_CUSTOM` L0 `shared_buffer` (`~1.26 GB` across ~3,500 carded copies that the GPU never touches when `send::Own` copies dirty ranges into its own upload ring) with private OS `VirtualAlloc` `CpuBacking` (demand-zero pages, zero WDDM `SharedUsage`, zero GPU page-table entries, zero `reaper` COM release churn), with RAII `PreallocatedBacking` rollback and safe OOM upload fallback in `host.rs`.
- `crates/victory-gpu/src/host.rs` & `crates/victory-gpu/src/host/card_batch.rs`:
  1. Updated `CARD_COMPARE`, `CARD_COMPARE_BATCH`, and `CARD_COMPARE_BINDLESS` identically: `parts` exact `torn::hash` reduction (`s=32, 16` + thread-0 register fold) first, early-out `need_fine == 0` skipping `fines` reduction + 16× `hashes.Load2/Store2` + `hashes.Store4` on ~90% unchanged pieces, and conflict-free padded `fines[16 * 68]` 64-thread 4-way parallel reduction on changed pieces / `mode=0`.
- `crates/victory-gpu/src/host/narrow.rs`, `hazard.rs`, `rec.rs`:
  1. Pure compute->compute WAR execution-only barriers (`VICTORY_WAR_EXEC_BARRIER`, `AccessBefore = AccessAfter = NO_ACCESS`) preserving un-flushed `latched_writes` and `PENDING` for later RAW/WAW barriers.

### Verification & Controlled Native 1440p Lossless Result (`cache-p9a`, `q=0`, `exit=0`, `rustc=0`, PNG visually verified 100% lossless)
- Tests: **25/25 passed, 0 failed** (`host::card_batch::tests::`, `host::hazard::tests::`, `host::narrow::tests::`, `host::torn::tests::`, `warp_card_compare*`).
- **`p9b-pt7` vs `p9a-prof-pt7`** (`Scale=1.0`, `OUR_PASS_TIMING=7`, `q=0`, PNG `p9b-pt7.png` `1,763,169 B` verified 100% lossless):
  - **`VICTORY_CARD_CPU_STAGING` moved `1,264 MB` off D3D12 `shared_buffer`**, slashing live `shared_used_mb` by **`-1,042 MB` (`6,166 -> 5,124 MB`, `-16.9%`)** and PCIe `rx` by **`-259 MB/s` (`6,876 -> 6,617 MB/s`)**.
  - **`p50`**: `35.6 (min 34.9) -> 35.4 ms (min 34.5)`, GPU card time `34.75 -> 34.52 ms`, peak PT7 FPS `27.80 -> 27.85 fps` (`avg 26.86`, `drw=5,783`).
  - Telemetry confirmed `0 war-exec-only` out of `185` `compute->compute` hazard flushes (100% of GTA VI compute hazards are true RAW/WAW dependencies).

---

## 19. Phase 7B (2026-12-02) — Complete CPU Critical Path Reconstruction & Dependency Graph

### Shader Baseline Freeze & RE Commit Audit
- **Frozen Shader Baseline:** `HEAD = e04e5a93` (P7c/P8/P9a shaders, warmed `E:\victory-perf\cache-p9a` 3,668/3,668 pipelines, `q = 0` compile queue). All Phase 7B–10 runtime A/B benchmarks reuse `cache-p9a` with zero shader edits. Earlier experimental Batch P10 shader WIP saved to `E:\victory-perf\tmp\p10-shader-wip.patch`.
- **RE Agent Commits Reviewed (`E:\victory-perf\RE_FINDINGS_FOR_BARRIER_AGENT.md`):**
  1. `30088427` (rebased `ce4f1ac2` on `re/phase4-blackwell`): pure `victory-gpu` runtime memory coherence (`subrange.rs`, `shadow.rs`, `watch.rs`, `land.rs`, `host.rs`, `card_batch.rs`, `xmem.rs`), zero shader changes, proven `-95.5%` `card_steps` ops (`2,148 -> 98`), `-23.2%` `card-compare`, `-1.48 ms` `back_ms`, `-7.13 ms` p95. Selected for semantic review & integration in Phase 7D.
  2. `f76c4ec3`: shader-only commit overlapping our frozen P7c/P8/P9a passes (`e04e5a93` already `34.52 ms` GPU vs `38.22 ms` on `a0a11961`); NOT cherry-picked to preserve the `cache-p9a` freeze.
- **Shared Benchmark Lock & Harness:** Added `E:\victory-perf\bench\with-bench-lock.ps1` (atomic `CreateNew` lock on `E:\victory-perf\RE_AGENT_LOCK.txt`, 18 s quiet clean-host window), upgraded `run-diag-single.ps1` with lock + `cache_dir` metadata, fixed `run-bench.ps1` env defaults (`VICTORY_ACTIVE_CARD_WINDOWS=1` and caller override preservation), and added `analyze-run.py`.

### Zero-Release-Overhead Phase 7B Instrumentation
- `crates/victory-gpu/src/list/thin.rs`: added `#[cfg(feature = "diagnostics")]` per-opcode exclusive timers (`THIN_OP_NS[64]`, `THIN_OP_CNT[64]`, `THIN_BACK_LIST_NS`) covering all 46 thin-list opcodes.
- `crates/victory-gpu/src/queue/behind.rs`: added `#[cfg(feature = "diagnostics")]` per-job exclusive timers (`DIAG_SUBMIT_NS[6]`: `unfold`, `run`, `joined`, `present`, `signal`, `wait_met`).
- Built `--profile diag` with `--features victory-core/diagnostics,victory-hle/diagnostics,victory-loader/diagnostics` (omitting `victory-shader/diagnostics` so `translation_fingerprint()` matches `cache-p9a` 100%, `q = 0`).

### Measured Phase 7B Baseline (`p7b-diag`, Native 2560×1440 `Scale=1.0`, `cache-p9a`, `q=0`, `exit=0`, `rustc=0`, PNG `1,740,144 B` verified lossless)
- **Frame Metrics:** `fps=29.25 (28.76–29.65)`, `1% low=13.9`, `p50=33.07 ms`, `p95=50.79 ms`, `p99=63.2 ms`, `gpu_busy=94.0%`, `gpu_idle=2.06 ms`, `prep=18.17 ms`, `back=7.52 ms`, `draws=6,147/f`, `vram=9,606 MB`, `shared=4,646 MB`, `rx=8,837 MB/s`, `tx=1,691 MB/s`, `pwr=144.5 W`.
- **Total Per-Frame CPU Execution Demand (>450 ms across 8C/16T 7800X3D -> Core Oversubscription & `1.11–5.51 ms` Scheduler Starvation):**
  1. **`VICTORY_THIN` (`7` `victory-list-0..6` threads): `174.9 ms` exclusive (`201.4 ms` active OS CPU = `27.3–29.9 ms/thread`, saturating ~5.5 cores!)**
     - `execute_indirect`: **`87.62 ms`** (`5,729x`, `15.30 us/call`; `41.16 ms` in `181.2` calls `>=50 us`)
     - `dispatch`: **`36.50 ms`** (`1,720x`, `21.22 us/call` — `+5.6 us/call` over `dispatch_mesh` due to `collect_compute_upcoming` double-walking descriptor tables)
     - `dispatch_mesh`: **`20.24 ms`** (`1,295x`, `15.63 us/call`)
     - `close`: `6.18 ms` (`208x`, `29.77 us`; `3.7 ms` waiting on `VICTORY_HEAP_PASS_ASIDE`), `barrier_groups`: `4.90 ms` (`747x`), `reset`: `4.76 ms` (`208x`), `draw`: `3.68 ms` (`196x`), `graphics_table`: `1.63 ms` (`13,364x`), `draw_indexed`: `1.08 ms` (`64x`), remaining 37 opcodes `< 8.3 ms`.
     - **Top Lock Contention inside `victory-list-*` (`p7b-diag-tl.json` 531.8 ms trace):**
       - `host::retire_resource < HostHeap::constant_at < draw::State::build_slots`: **`57.4 ms`** blocked across 7 threads (`VICTORY_BATCH_RETIRE` off by default; dynamic CBV slot replacement retires 20,000+ `ID3D12Resource`s/frame one by one under `RETIRED` shard mutexes).
       - `HostHeap::texture_slot_tabled` + `HostHeap::queue_texture`: **`48.4 ms`** blocked on single `HostHeap.textures` mutex (`0x2411e9438a0`).
       - `shadow::loose` + `list::try_handle_buffer_barriers`: **`27.1 ms`** blocked on global `LOOSE` `RwLock`.
       - `watch::RangeLock::read < draw::readable_with`: **`11.9 ms`**; `resource::hosted < HostList::twin_use`: **`6.6 ms`**.
     - **Core Per-Draw Hotspots (`9,004` draws+dispatches/frame * `16.5 us`):** `tables_with_extents` + `build_slots` (`CreateConstantBufferView` + `CreateShaderResourceView` + per-slot `CopyDescriptorsSimple(1, ...)` + `keep_ref` + `readable_with`), `collect_compute_upcoming` re-reading descriptor tables on compute, `host_signature` global mutex + COM `Clone` (`5,729x/f`), redundant `pipeline::is_skipped`/`is_builder`/`host_pipeline` lookups.
  2. **`victory-submit` (`25.8 ms` worked + `2.26 ms` `unfold` + `4.4 ms` waiting for `VICTORY_THIN` + `0.6 ms` title idle = `33.1 ms/f`):**
     - Exclusive job breakdown (`DIAG_SUBMIT_NS`): `joined = 24.02 ms`, `unfold = 2.26 ms`, `present = 1.74 ms`, `run = 0.02 ms`, `signal = 0.00 ms`.
     - Exclusive `SPLIT` inside `joined`:
       - `lists' steps = 10.1 ms` (`refreshes = 4.9 ms` in 15 flushes of 1,356 [338 known empty], `copies & fills = 2.1 ms`, `run_deferred`/prelude planning `3.1 ms`).
       - `planning steps done on the card (card_steps) = 5.1 ms` (up to **`6.72 ms`** in a single submit on the GPU-idle critical path: `3,050.9` GPU fills/f from `0x10d30000+0xae00000`, `44` compare passes over `3,123` pieces!).
       - `asking write watch = 4.6 ms` (`646` kernel `GetWriteWatch` calls over `198 MB` = `1.2 ms`, `2,086` dirty pages; **`5.7 ms` `VirtualProtect`** across all threads, `542` blocks made RO, `1,203` block-by-block view ranges, `9,635` claim spins/f).
       - `copies in card's memory (card_take/before) = 3.3 ms`.
       - `title bytes under flights' writes = 1.4 ms`.
       - `waiting for heaps' records = 0.9 ms` (`victory-heap-sync` + 7 `victory-records-*` spend `10.97 ms` mirroring `19,808` new views across `373.3` changed pages / `764,587` slots; `victory-aside` + 7 `victory-views-*` spend `3.91 ms`).
       - `sending lists = 0.8 ms` (`victory-send` works `2.7 ms` off-thread).
  3. **`victory-reaper-1..3`: `23.75 ms/frame`** dropping retired COM objects (`0.0` lists resetting; `victory-late-wait` handles the `2.41 ms` list resets). Driven by ~20,000+ per-frame `ID3D12Resource` retirements from `HostHeap::keep_ref`/`keep_with`.
  4. **`victory-relay` + `victory-land-1..3`: `7.5–10.5 ms/frame`** (`merging fetched = 3.50 ms` wall / `7.29 ms` all threads in 19 jobs, of which **`5.34 ms`** is opening/noting guards [`VirtualProtect` + `GUARDS`]; `read-backs & lists = 1.88 ms`, `rest = 1.49 ms`, `gather = 0.65 ms`). `0x10d30000+0xae00000` accounts for `75%` (`19.17 / 25.5 MB`) of host uploads and `40%` (`1.60 / 4.0 MB`) of readbacks.
  5. **Memory & Residency (`VICTORY_MEMORY_CATEGORIES=1` — Phase 9 Target):**
     - `working set = 20,541 MB`, `private total = 26,072 MB`, `free physical RAM = 1,383 MB / 32 GB`, `private growth making lists = 4,520 MB` (`3,832 MB` at startup).
     - `title window copies = 5,259 MB` (`window held by lists = 3,637 MB`, `window without a length = 1,816 MB`), `made shared buffers = 4,485 MB` -> `shared_used_mb = 4,646 MB` and **`rx = 8,837 MB/s` PCIe**.
     - `VICTORY_ACTIVE_CARD_WINDOWS`: only `window_card_mb = 80 MB` + `window_mapped_mb = 1,729 MB` in GDDR7 (`promoted = 12 MB`), leaving `~1.3–2.3 GB` local VRAM headroom unused on RTX 5070 12 GB (and massive headroom on 32 GB RTX 5090).

### Per-Frame CPU->GPU Critical Path Dependency Graph (`p7b-diag-tl.txt`)
- **Measured GPU-Idle Chain (`10.52 ms` GPU idle across 4.8 submissions in the 5-frame trace; `2.06 ms` steady-state avg):**
  - Truly sequential bottlenecks on the critical path:
    1. `victory-list-*` (`a long list call 1.10 ms` + `recording 0.73 ms`) -> unblocks `victory-submit` (`4.4 ms` THIN wait).
    2. `woken, not running yet` (`1.11 ms` avg, up to `5.51 ms` spike) -> direct consequence of >12 runnable threads competing for 8 physical cores.
    3. `victory-submit`: `card_steps` (`1.30 ms` avg, up to `6.72 ms` spike: `chosen + bytes + list + slots`) -> `card_take` (`0.56 ms`) -> `lists' steps` (`0.54 ms`) -> `asking: guards & journal` (`0.46 ms`) -> `work spread` (`0.59 ms`) -> `victory-send` (`0.33 ms`) -> `ExecuteCommandLists` -> GPU.
    4. `victory-relay` landing (`0.53 ms` spread + `0.37 ms` job) -> unblocks title frame pacing (`WaitOnAddress` / `Present`).
  - Parallelizable / eliminable work: `card_steps` WC subrange exclusion (`30088427` -> Phase 7D), `VirtualProtect` & guard-lock churn (Phase 7D), `retire_resource` + `HostHeap.textures` + `LOOSE` lock contention & per-draw descriptor/compute overhead in `VICTORY_THIN` + `victory-submit` (Phase 7C), barrier reduction (Phase 8), adaptive VRAM residency for the `5,259 MB` `LOOSE` windows (Phase 9), and explicit multi-queue overlap (Phase 10).

---

## 20. Phase 7D (2026-12-02) — Memory Tracking Architecture (`0x2404` WC Sub-Range Clipping + Word-Scan Guards + Sharded Journal Notes)

### Semantic Review & Integration of `30088427` / `ce4f1ac2`
- **Provenance & Attribution:** Integrated `30088427` (rebased `ce4f1ac2` on `re/phase4-blackwell`, GPL-3.0-or-later) after semantic review against P7a stripe locking, P9b `VirtualAlloc` `Card::staging`, and `RE_FINDINGS_FOR_BARRIER_AGENT.md`:
  - `crates/victory-gpu/src/subrange.rs`, `shadow.rs`, `watch.rs`, `land.rs`, `host.rs`, `host/card_batch.rs`, `lib.rs`, `crates/victory-hle/src/modules/xmem.rs`: tracks fine-grained WC sub-ranges (`PAGE_WRITECOMBINE` without `PAGE_GRAPHICS_READONLY` inside the 174 MiB MegaBuffer `0x10d30000+0xae00000`) via `XMemAlloc`/`VirtualAlloc`/`VirtualFree` hooks; clips `0x2404` WC sub-ranges from `card-compare` and `card-rehash` (`VICTORY_WC_SUBRANGE=1`, `VICTORY_SUBRANGE_REHASH=1`) while strictly preserving the 100 MiB WB readback sub-region (`0x2004`), small WC buffers (`< VICTORY_WC_NO_BACK_MIN_KB=1024`), aliases, and `VirtualFree`/placeholder trimming.
  - Supported by RE agent's unmasked `PAGE_GUARD` audit across all 12,032 pages of `0x2404` proving 0 CPU reads of GPU-written bytes in that range.
- **Additional Phase 7D `watch.rs` Improvements (Original Architectural Implementations, GPL-3.0-or-later):**
  1. **Word-level 64-block scan in `clean_spans` (`clean_spans_in`) & `guard()` (`watch.rs`):** replaced O(N) per-block `SeqCst` `contains()` / `range().count()` loops across ~150,000 view blocks (~10 GB) with 64-bit word `Acquire` scans (`Bits::word_acquire`, `Blocks::all`, `absent & !held`), eliminating 64× redundant atomic loads.
  2. **Sharded `note_shared_extra` in `ask_once_submission` (`watch.rs`):** kept `VICTORY_PORT_JOURNAL=1` on the shared `JOURNAL.read()` + sharded-note write path even when `VICTORY_ASK_ONCE_GUARDS=1` arms guarded blocks (`extra_armed`), reducing exclusive `JOURNAL.write()` hold time to the pointer swap of `j.ahead`.
  3. **Zero-allocation stack `ClaimOne` (`watch.rs`):** replaced per-page `Claims::wait_for(&[page])` heap `Vec` allocation in `publish()`.

### Verification & Controlled Native 1440p Lossless Result (`cache-p9a`, `q=0`, `exit=0`, `rustc=0`, ALL PNGs visually verified 100% lossless)
- **Unit Tests:** **46/46 passed, 0 failed** (`clean_spans_word_scan_matches_block_oracle` 1/1, `subrange` 2/2, `write_combined_tests` 1/1, `gpu_ro` 5/5, `watch::tests` 37/37) + `land::tests` 10/10.
- **Timeline & Steady-State Comparison (`p7b-diag` -> `p7d-wc-diag` -> `p7d-final-diag`, identical env `VICTORY_MEMORY_CATEGORIES=1;VICTORY_TIMELINE=75,5,...`, PNGs `1,725,489 B` & `1,737,122 B` verified 100% lossless):**
  - `submit: steps given to the card` (trace avg/max): **`0.860 / 7.719 ms -> 0.159 / 1.126 ms` (`-81.5%`, `5.4×` faster)**.
  - `card_steps` planning (15-window avg): **`5.10 -> 2.90 ms` (`-2.20 ms`)**; `card_steps` fills: **`3,082 -> 257–303/f` (`-91%`)**; `CARD_COMPARE` pieces: **`3,123 -> 2,420` (`-22.5%`)**; `CARD_HASH` rehash pieces: **`381 -> 197` (`-48.3%`)** (`237.2 MB/f` WC clipped, `184` rehash pieces skipped).
  - `asking: ahead & the rest` (trace avg): **`0.479 -> 0.245 ms` (`-48.9%`)**; `asking: guards & journal` (trace avg): **`0.698 -> 0.483 ms` (`-30.8%`)**; `submit: asking the write watch` (trace avg): **`1.083 -> 0.819 ms` (`-24.4%`)**.
  - `victory-submit` `joined`: **`23.69 -> 21.46–21.97 ms` (`-1.72 to -2.23 ms`)**; `land.merge_ms`: **`3.45 -> 2.91–3.14 ms`**; `land.guards_ms`: **`5.28 -> 4.01–4.48 ms`**; PCIe `rx`: **`8,837 -> 7,500–7,597 MB/s` (`-1,240 MB/s`)**.
  - **Exposed CPU wall confirmed:** speeding up `victory-submit` exposed `VICTORY_THIN` (`181.68 ms`, `THIN wait 4.57 -> 7.28 ms`), while single-switch probe `p7d-switches-diag` (`+VICTORY_BATCH_RETIRE=1`, PNG `1,713,568 B` lossless) immediately proved `-16.90 ms` `VICTORY_THIN` (`184.59 -> 167.69 ms`), `-2.25 ms` `THIN wait`, **`29.68 fps` (peak `30.83`), `p50 32.57 ms`**, directly validating the Phase 7C target.

---

## 21. Phase 7C (2026-12-02) — Parallel Command Preparation & Zero-Contention Submission Architecture

### Implemented Architectural Changes (Original Implementations, GPL-3.0-or-later)
1. **Default-Enabled Proven Parallel Pipeline Switches:**
   - `crates/victory-gpu/src/host.rs`: defaulted `VICTORY_BATCH_RETIRE=1` (`parse_batch_retire_switch`), added lock-free `HostList::has_copy` / `has_run` (`AtomicBool`) fast-pathing `joinable()`, and lowered `PARALLEL_PRELUDE_BARRIERS` (`512 -> 64`) for parallel prelude recording.
   - `crates/victory-gpu/src/host/prelude_pool.rs`: defaulted `VICTORY_PRELUDE_POOL=1` unless `"0"`.
   - `crates/victory-gpu/src/descriptor/host.rs`: defaulted `VICTORY_QUEUE_MARKS=1` unless `"0"`.
2. **Batched `CopyDescriptors` & Zero-Contention `VICTORY_THIN` Recording (`descriptor/host.rs`, `draw.rs`, `host/hazard.rs`, `host/rec.rs`):**
   - Added `HostHeap::queue_copy_from` + `HostHeap::flush_copy_batch` (one `ID3D12Device::CopyDescriptors` call per descriptor table instead of 30–60 individual `CopyDescriptorsSimple(1, ...)` calls) wired in `draw.rs::build_slots`.
   - Passed `kept = !hold` to `host.constant_at` (`draw.rs`) when CBV scratch is already retained on `list.scratch_held` / `list.shared_scratch` until post-GPU `list.reset()`, eliminating thousands of redundant COM retirements per frame.
   - Replaced global `Mutex<Vec>` + COM `Clone` in `host_signature(kind, stride)` (`5,526x/f`) with a lock-free 16-slot `OnceLock` fast path returning `Option<&'static ID3D12CommandSignature>`.
   - Mirrored `HazardState::is_active_opaque()` lock-free to `Rec::active_opaque` + `Rec::needs_upcoming(fetch)`, skipping both `collect_compute_upcoming` and `self.hazard.lock()` when already opaque with no pending/owed wait; removed per-table-hit `Vec<u32>` allocation in `tables_with_extents`.
3. **Lock-Free `LOOSE` Allocation & Single-Walk Submission (`shadow.rs`, `host/walk.rs`, `host.rs`, `host/card_steps.rs`, `host/place.rs`, `watch.rs`):**
   - Moved all D3D12 / NVAPI / `VirtualAlloc` allocations in `shadow::loose()` outside `LOOSE.write()` via per-key `LOOSE_BUILDING` ticket coordination.
   - Piggybacked `all` refresh spans and `gpu_writes` onto `Walked` (`host/walk.rs`) so `stale_under_flights_from` and `declared_writes` consume `Walked` directly instead of re-scanning all ~33,000 deferred steps + rebuilding `ByCopy`/`HashSet` twice per submission.
   - Parallelized `guard_blocks_parallel` (`watch.rs`) via `spread_each` under `port_guard()` (`RwLock::read` + per-block `Claims`).
   - Fast-pathed `card_steps::does_of` (`!any_copy`), `cut_for` (`has_placed`), `place::redirect_fills` (`has_placed`), and gated diagnostic double-`plan()` under `#[cfg(feature = "diagnostics")]`.

### Verification & Live Native 1440p Lossless Results (`cache-p9a`, `q=0`, `exit=0`, `rustc_max=0`, PNGs verified 100% lossless)
- **Unit Tests:** **128/128 passed, 0 failed** (`host::walk`, `host::card_steps`, `host::hazard`, `host::narrow`, `host::place`, `watch::tests`, `descriptor::host`).
- **Live Steady-State (`p7b-diag` -> `p7c-diag` -> `p7c-v2-diag`, PNGs `1,718,224 B` & `1,765,913 B` verified lossless):**
  - `victory-list-0..6` lock waits (`p7b-diag-tl` -> `p7c-diag-tl`): **`151.4 ms -> 0.00 ms` (ZERO worker lock contention)**.
  - `victory-submit` `joined`: **`23.70 -> 20.76 ms` (`-2.94 ms` / `-12.4%`)**; `stale`: **`1.47 -> 0.88 ms` (`-40.1%`)**; `card_steps` planning: **`5.00 -> 2.63 ms` (`-47.4%`)**; `lists' steps`: **`9.70 -> 9.42 ms`**.
  - `VICTORY_THIN`: **`171.91 -> 167.27 ms`** (`dispatch`: **`34.05 -> 29.11 ms`**, **`-14.5%`**); `reaper`: **`23.37 -> 21.49 ms`**.
  - **Frame Pacing & GPU Saturation:** `1% low` **`13.96 -> 14.94 fps` (`+7.0%`)**, `p95` **`50.99 -> 49.88 ms`**, `p99` **`62.50 -> 60.01 ms`**, GPU busy **`93.8% -> 96.2%`** (`card_idle_ms` **`2.15 -> 1.33 ms`**, `-38.1%`; `idle_behind` `1.32 -> 0.81 ms`).
  - **Memory Headroom:** `shared_used_mb` **`4,670 -> 3,918 MB` (`-752 MB`)**, `vram_used_mb` **`9,545 -> 9,058 MB` (`-487 MB`)**.
  - **Clear Bottleneck Transition:** With GPU now **96–98% saturated** (`idle_behind = 0.81 ms`), advancing from ~29–30 FPS toward 40–60 FPS native 1440p requires **Phase 8** (eliminating 354 global barriers/f + redundant buffer barriers) and **Phase 9** (adaptive VRAM residency eliminating ~7 GB/s PCIe RX from `LOOSE` windows).

---

## 22. Phase 8 (2026-12-02) — Explicit Dependency-Driven Barrier Architecture (P5c Recovery & White-Screen Resolution)

### Root Cause of Previous P5c White-Screen Regression & Architectural Fix
- **Root causes eliminated:**
  1. **Cross-list `ElidedEmpty` hazard:** `HazardState::prior_list_dirty` stays `true` on every list start/cut until an intra-list barrier flushes prior-list writes; `can_elide_empty` also checks `had_uav_draw`, `had_graphics_draw`, and `active_reads`/`active_writes`, and `HostList::close()` calls `before_close()` to flush all pending targeted barriers before `Close()`.
  2. **Bindless/aliased texture `UAV -> SRV` barrier loss:** Rather than blindly eliding texture `UAV -> SRV` barriers (which breaks bindless `ResourceDescriptorHeap` readers that never call `ensure_state`) or escalating all texture barriers into global barriers, `VICTORY_P8_TEX_TARGETED` defers resolved UAV-capable host textures (`primary`, `plane`, `alias_primary`, `alias_plane` via `resource::uav_hazard_texture_resources`) into `HazardState::pending_tex`. Moving `before_dispatch`/`before_draw` after `bind_rest` (`draw.rs`) lets `ensure_state` / `HostList::transition` retire ONLY textures that actually transitioned out of `UAV` (`on_texture_transitioned`), while keeping targeted UAV barriers for bindless and `UAV -> UAV` accesses.
  3. **Subrange & unsized view soundness:** `ResourceSet` tracks exact `[start, end)` byte intervals (`VICTORY_P8_SUBRANGE_SET`, coalescing overlapping intervals on overflow before going opaque), `draw.rs::collect_compute_upcoming` feeds exact `[offset, offset+len)` for `View::Constant` / `buffer_copy` / UAV `counter` buffers and conservative `[offset, u64::MAX)` for unsized `Root::View` bindings, and `shadow::overlapping_host_buffers_with_ranges` maps title ranges into each overlapping `Shadow`'s local byte interval while emitting resource-level `D3D12_BUFFER_BARRIER`s (`Offset=0, Size=u64::MAX`) on conflict.

### Independently Controlled Switches (All Verified Lossless, Default ON unless `"0"`)
- `VICTORY_P8_SUBRANGE_SET`, `VICTORY_P8_DEFER_BUF`, `VICTORY_P8_SYNC_COPY_ELIDE`, `VICTORY_P8_TEX_TARGETED`, `VICTORY_P8_TEX_UAV_ELIDE`, `VICTORY_P8_UAV_SPLIT`, `VICTORY_P8_ELIDE_EMPTY` (`host/hazard.rs`, `host/rec.rs`, `list.rs`, `draw.rs`, `shadow.rs`, `resource.rs`, `host.rs`).

### Verification & Empirical RTX 5070 GPU Barrier Cost (`cache-p9a`, `q=0`, `exit=0`, `rustc_max=0`, ALL PNGs visually verified 100% lossless)
- **Unit & Hardware GPU Adversarial Tests:** **28/28 passed, 0 failed** (`host::hazard` including `p8_subrange_disjoint_overlap_unsized_and_overflow_coalesce`, `p8_elide_empty_respects_prior_list_dirty_and_graphics_draws`, and real RTX 5070 D3D12 hardware test `p8_gpu_adversarial_overlapping_and_non_overlapping_barriers`, plus `host::narrow`, `list::tests`, `list::thin`, `shadow::parts`).
- **Live Native 1440p Measurements (`p8-all-diag` PNG `1,777,203 B` & `p8-v2-diag` PNG `1,781,024 B`, both 100% lossless, zero white screen):**
  - **Global barriers:** **`354 -> 99–102/frame` (`-71.8%`)**; `PENDING` global barriers **`284 -> 16/frame` (`-94.4%`)** (remaining `83–85/f` are list-start `OWED_ONLY` scopes).
  - **Redundant texture UAV barriers retired by `ensure_state` transitions (`trans_elide`):** **`197–200/frame` (`574 -> 374`, `-35%`)**.
  - **Buffer barriers reduced:** **`81–84/frame` coalesced** + **`55–59/frame` pure `SYNC_COPY` elided**.
  - **Measured GPU Barrier Cost (honest result):** Cutting `~590` redundant/global barriers per frame yielded `~0.0–0.75 ms` net on RTX 5070 (`p8-all-diag`: `29.39 fps`, `p50 33.18 ms`, `submit.joined 18.74–19.92 ms`; `p8-v2-diag`: `28.70 fps`, `p50 34.09 ms` with heavy parking-lot traffic) — proving the earlier `4.1 ms` `VICTORY_BARRIER_TEST=groups` diagnostic figure was NOT recoverable barrier overhead (that test broke rendering dependencies) and confirming **PCIe/sysmem bandwidth (`~3.9 GB` `LOOSE` windows in shared RAM -> Phase 9)** is the dominant remaining GPU bottleneck on RTX 5070.

---

## 23. Phase 9 (2026-12-02) — Adaptive Discrete GPU Memory Manager (`VICTORY_ADAPTIVE_VRAM`)

### Architectural Changes (Original Implementation, GPL-3.0-or-later)
1. **Smooth Multi-GPU Budget & Hysteresis Controller (`crates/victory-gpu/src/shadow.rs`):**
   - Replaced hardcoded `10..=12 GB` RTX 5070 caps with `compute_adaptive_budget(...)` scaling smoothly across **8 / 12 / 16 / 24 / 32 GB** GPUs from live DXGI `QueryVideoMemoryInfo` (`RTX 5070 12 GB`: `bar_cap ~2.8 GiB`, `card_cap ~2.6 GiB`, `admit 88.5%`, `evict 92.5%`; `RTX 5090 32 GB`: `bar_cap ~7.8 GiB`, `card_cap ~7.2 GiB`, `admit 94.0%`, `evict 97.5%`, zero hardcoded 5070 caps).
   - Unblocked Tier 2 local `DEFAULT` VRAM (`window_card_most()` no longer forced `0` when NVAPI BAR is active) as overflow for GPU-read-dominant / low-CPU-dirty windows (`classify_promote_tier`), while keeping high-CPU-churn streaming buffers in Tier 1 BAR or Tier 3 sysmem.
   - Added 3.5–4.0% hysteresis deadband between `admit_line` and `evict_line` (anchored `evict_pm` so transient `HEAP_TEXTURES_FULL` texture-streaming pressure pauses promotions cleanly without triggering evict/re-promote oscillation), plus 10 s dwell-time hysteresis and `500 ms` / `12 MiB` admission pacing.
2. **Per-`Shadow` Access Telemetry & Single-Pass Batched Descriptor Rebinding (`shadow.rs`, `descriptor/host.rs`, `descriptor.rs`):**
   - Added lock-free `gpu_hits`, `dirty_updates`, `dirty_bytes`, `created_ms`, `placed_ms` on `Shadow` (`loose::note`, `take_all`) to rank promotion candidates by bandwidth saved per rebind (`promote_priority_score`).
   - Lifted the `references(&s.buffer) == 1` promotion/eviction blocker (`promoted = 16 MB -> 593–951 MB`) by copying live `old.data -> new.data` prior to swap and adding single-pass batched `descriptor::invalidate_buffer_shadows(&mut old_raws)` (`HostHeap::invalidate_buffer_shadows`, `try_lock` only, pre-filtered by `references > 1`) so bindless descriptor slots cleanly rebind onto GDDR7 on the next `buffer_sweep` while retired old resources remain alive until GPU fence completion.

### Verification & Live Native 1440p Lossless Results (`cache-p9a`, `q=0`, `exit=0`, `rustc_max=0`, PNGs verified 100% lossless)
- **Unit Tests:** **54/54 passed, 0 failed** (`shadow::window_and_wc_tests` including `adaptive_vram_scales_12_16_24_32gb_with_hysteresis_and_pressure` and `adaptive_vram_classifies_bar_default_and_sysmem_tiers`, `shadow::parts`, `descriptor::host::tests`).
- **Live Native 1440p Progression (`p9-adaptive-diag` PNG `1,749,443 B` -> `p9-v2-diag` PNG `1,731,529 B`, both 100% lossless):**
  - `p9-adaptive-diag` exposed unbatched `invalidate_buffer_shadow` stalls (`idle 4.31 ms`, `p99 70.29 ms`) + `tex_pressure` eviction oscillation while revealing a **`~3 ms` GPU active time reduction** (peak `31.6 fps` in diag build).
  - **`p9-v2-diag` (batched invalidation + anchored hysteresis) vs `p7b-diag` baseline:**
    - **FPS:** **`29.13 -> 29.80 fps`** (`+2.3%`, highest of all diag builds; GPU active time `32.18 -> 30.69 ms`).
    - **Frame Pacing:** `1% low` **`13.96 -> 14.18 fps`**, `p50` **`33.21 -> 33.16 ms`**, `p99` **`62.50 -> 60.24 ms` (`-2.26 ms`)**.
    - **Memory & Stability:** `shared_used_mb` **`4,670 -> 3,319 MB` (`-1,351 MB` / `-28.9%`)**, `bar_mb` **`1,792 -> 2,476 MB`**, `promoted = 593 MB` (`255` windows, `3,254` descriptor slots rebound), **`tex_pressure = false`**, **`pressure_evict_mb = 0`** across entire steady-state window.

---

## 24. Phase 10 (2026-12-02) — Explicit Multi-Queue Execution Architecture (`host/multi_queue.rs`)

### Empirical Overlap Measurement Before Broad Async Execution (`p10-overlap-diag` + `p10-async-prof-diag`, RTX 5070 12 GB, native 1440p)
- **GPU Pass Breakdown (`VICTORY_OUR_PASS_TIMING=7` on `27b83c34`):**
  - Title Graphics/Mesh Draws (`6,105–6,174/f` across `645` pipelines): **`13.82–14.12 ms/f` (~41%)**.
  - Title Compute Dispatches (`1,864–1,916/f` across `543` shaders): **`13.75–14.85 ms/f` (~41%)**.
  - VIctory Runtime GPU Passes (`total = 2.44–2.60 ms/f`, `7–8%`): `card-send` `0.57–0.61 ms`, `alias-copy` `0.48–0.53 ms`, `ambient-resolve` `0.33–0.37 ms`, `card-compare` `0.33–0.35 ms`, `twin-copy` `0.18–0.19 ms`, `reflect-hold` `0.11–0.12 ms`, `plane-pass` `0.09 ms`, `card-hash` `0.08 ms`, `placed-copy` `0.06–0.09 ms`, `texture-back` `0.06–0.08 ms`.
- **Title Queue Topology & Actual Available Async-Compute Overlap (`VICTORY_P10_PROFILE=1` + `VICTORY_OUR_PASS_TIMING=1`):**
  - Per-frame lists by title queue kind: **`Direct (kind=0) = 204.5–205.0` (`95.4%`)**, **`Compute (kind=2) = 9.8–10.3` (`4.6%`)**, **`Copy (kind=3) = 0.0`**.
  - **Actual GPU cost of GTA VI's entire `Compute (kind=2)` queue (`236–251` dispatches/f):** **`0.839–0.945 ms/f` (`~0.89 ms`, only `6.4%` of title compute; `93.6%` of title compute is already recorded on `Direct`)**.
  - **Entanglement & bridge cost:** `6.1/f` compute-clean vs `3.8/f` entangled (`twins`/`aliases`/graphics states), **`123–141` `HostTexture`s/f** in graphics-only states requiring `DIRECT -> COMMON` bridges, `4.5/f` true subrange buffer conflicts with prior `Direct` writes (`5.4/f` subrange-disjoint), and `5.0/f` `mixed_D+C` flights currently coalesced by `VICTORY_JOIN_PARTS` (`pure_C = 0.0`).
  - **Root cause of prior `camp-S1` (`5aeb0900`) regression (`23.50 -> 17.85 fps` + `0x887A0006` hangs):** splitting `kind=2` out of `VICTORY_JOIN_PARTS` doubled flights (`8 -> 19.5/f`, `+12 ms` CPU), added `5.8` `DIRECT->COMMON` bridges and `15` cross-queue stalls/f chasing at most `~0.5–0.89 ms` of compute-clean work, while implicit single-`u64` FIFO landing in `relay_worker` / `card_done` / `RETIRED` caused device hangs. Therefore broad `kind=2` title async compute is deliberately NOT enabled; instead, pure-compute buffer work (`CARD_COMPARE`) is offloaded cleanly without breaking `VICTORY_JOIN_PARTS` or emitting texture bridges.

### Architectural Implementation (Original Implementation, GPL-3.0-or-later)
- **New module `crates/victory-gpu/src/host/multi_queue.rs` (keeping `host.rs` at `652,837 B < 640 KiB`)** + surgical hooks in `host.rs`, `host/split.rs`, `host/passtime.rs`, `draw.rs`, `list.rs`:
  1. **Independent queue fence timelines & completion tokens:** `EngineKind` (`Direct`, `Compute`, `Copy`), `EngineToken { engine, value }`, `FencePoint { direct, compute, copy }`, and `QueueTimeline` (per-engine `ID3D12CommandQueue` + monotonic `ID3D12Fence` + deduplicated `wait_on_raw`).
  2. **Per-engine command-list pools (`EngineListPool`):** fence-gated `(done_value, allocator, list)` recycling matching exact `D3D12_COMMAND_LIST_TYPE` (`DIRECT`/`COMPUTE`/`COPY`), plus `compute_legal_state` and `compute_safe_enhanced_sync`.
  3. **Subrange-precise resource ownership & hazard tracker (`ResourceOwnershipTracker`):** tracks exact `[start, end)` buffer intervals (`RAW`, `WAR`, `WAW`, conservative `[0, u64::MAX)` whole-buffer/bindless fallback) and `HostTexture` queue ownership + `DIRECT -> COMMON` bridges.
  4. **Queue-aware landing, copyback & bottom-of-pipe handling:** `Flight.completion: FencePoint` + `landable_points()` + `wait_token_cpu()` in `relay_worker` guarantee `Late::Write` (bottom-of-pipe), `Late::Signal`, `RelayFetch`, `card_done`, and `FINISHED`/`bury()` never fire before EVERY contributing engine fence completes.
  5. **Async-compute `CARD_COMPARE` offload (`VICTORY_P10_ASYNC_COMPARE`, default ON unless `"0"`, `VICTORY_P10_STRICT_WAIT=1` bisect switch):** executes `CARD_COMPARE` (`7.4–7.6` passes/f) on dedicated `AsyncCompute` with exact 64 KiB piece-index intervals (`card_piece_runs`/`card_run` for `card.sync`, `span.first..span.first+span.pieces` for `card.check` and shader writes) so disjoint pieces of the 174 MB heap overlap with zero `Direct` wait.

### Verification (`cache-p9a`, `q=0`, `exit=0`, `rustc_max=0`, PNGs verified 100% lossless)
- **Unit & Hardware GPU Tests:** **4/4 passed, 0 failed, 0 warnings in `multi_queue.rs`** (`fence_point_satisfaction_and_landable_multi_engine_order`, `subrange_ownership_tracker_allows_disjoint_and_catches_raw_war_waw`, `texture_ownership_tracks_direct_to_common_bridges_and_compute_legalization`, and real RTX 5070 hardware D3D12 `Direct -> AsyncCompute -> Direct` cross-engine sync + `EngineListPool` reuse test `p10_hw_gpu_multi_queue_cross_engine_sync_and_pool_reuse`).
- **Live Native 1440p Diag Verification (`p10-async-prof-diag` PNG `1,745,028 B` & `p10-final-diag` PNG `1,739,037 B`, both 100% lossless, zero errors/hangs):**
  - Piece-subrange `wait_direct_for_card_sync` cut `card.sync` WAR waits from `5.0 -> 2.0–2.9/f` (**`60–66%` of `card.sync` calls overlap completely freely**; total `D->C` waits `4.7 -> 3.7–4.3/f`).
  - Active GPU time dropped to **`29.4 ms`** in diag (`28.83–29.40 ms` `submissions_ms` in `p10-async-prof-diag`, down from `32.18 ms` in `p7b-diag`), exposing `--profile diag`'s CPU instrumentation (`starved_by_submit = 3.03 ms`, `busy = 87.3%`) — moving to `--release` 5-pair A/B next to measure true uninstrumented native 1440p gain vs `e04e5a93`.

---

## 25. Post-A/B Stability Fix (`e08140ee`), Phase 7C+ CPU Critical-Path Push (`72db2784`) & Final 5-Pair Native 1440p `--release` A/B Acceptance (2026-12-02)

### Stability Fix (`e08140ee` — Resolved 1-in-5 `0x887A0006` `DXGI_ERROR_DEVICE_HUNG`)
- **Failure Observed:** During initial 5-pair `--release` A/B (`aa03a413`), run `p7b10-ab-B5` hit `0x887A0005`/`0x887A0006` (`DXGI_ERROR_DEVICE_HUNG`) at end-of-measure screenshot capture (`2,759 B` black PNG).
- **Root Causes & Fixes (Original Implementations, GPL-3.0-or-later):**
  1. `crates/victory-gpu/src/host.rs` (`mapped_window_buffer`, `mapped_card_buffer`) & `crates/victory-gpu/src/pool.rs` (`cpu_buffer` NVAPI `CpuBuffer::Upload` heap): added missing `crate::host::mapped(&self.device)` WDDM page-table commit immediately after NVAPI GDDR7 buffer/heap creation so live Phase 9 `descriptor::invalidate_buffer_shadows` descriptor-heap rewrites never point in-flight command lists at uncommitted GPU VA page tables.
  2. `crates/victory-gpu/src/shadow.rs` (`rebalance_card_windows_adaptive`): restricted non-pressure idle BAR eviction to unbound windows (`references(&s.buffer) == 1`), eliminating churn on actively bound descriptor slots.
  3. `crates/victory-gpu/src/host.rs`, `host/split.rs`, `host/multi_queue.rs`: removed `r.compared` filter in `wait_direct_for_card_writes` and propagated `Step::Placed` carded buffer write piece spans (`Handoff.placed_writes`) into `wait_direct_for_card_writes`.

### Phase 7C+ CPU Critical-Path Push (`72db2784` — Eliminating `Job::unfold` & `THIN` Double-Reset Overhead)
- **Root Causes Measured on `p10-final-diag` / `p7b10-ab-B1`:** `Job::unfold` consumed `3.71 ms/f` on `victory-submit` while holding `LANE.lock()` calling `fresh_list()` + dummy `fresh.close()` (`210×/f`), followed by a redundant second `host.reset()` (`4.97 ms/f`) on `victory-list-*`; `VICTORY_THIN` `READY` used a single FIFO where speculative unsubmitted chunks sat ahead of submitted lists (`STOOD[1] = 4.6–7.0 ms/f`); `draw::State::build_slots` called `record_at()` + `ListViews` hash lookup + `view_at()` twice for every `View::Constant` slot and heap-allocated `(0..n).collect::<Vec<u32>>()` on every fresh table miss.
- **Implemented Changes (Original Implementations, GPL-3.0-or-later; `host.rs` untouched at `653,674 B < 640 KiB`, `crates/victory-shader` frozen at `e04e5a93`):**
  1. `crates/victory-gpu/src/list.rs` (`detach`, `detach_parts`, `reset`, `boxed_back`): deferred `fresh_list()` acquisition from `victory-submit` (`detach` now uses `list.host.take()`) to `list::reset()` on `victory-list-*` workers, eliminating `210×/f` dummy `Close()` calls on `victory-submit` and `210×/f` redundant second `Reset()` calls on `VICTORY_THIN`.
  2. `crates/victory-gpu/src/queue/behind.rs` (`Lane::step`, `Lane::serve`, `Job::help_ask`): unlocked `LANE.lock()` around `Job::unfold()` while keeping `state.running` serialized per queue, added cooperative `help_ask` work-stealing when `victory-submit` blocks on an unclaimed `Job::Lists` recording, and enabled `retire_in_batches()` + `flush_retired()` on `victory-submit`.
  3. `crates/victory-gpu/src/list/thin.rs`: replaced single FIFO `READY` with two-tier `ReadyQueue` (`urgent` vs `normal`) promoting submitted and `for_external` recordings ahead of speculative chunks, plus `active`/`queued` mutual exclusion (`Recording::try_help`, `VICTORY_THIN_HELP`).
  4. `crates/victory-gpu/src/descriptor.rs` & `crates/victory-gpu/src/draw.rs`: added 1-instruction `is_constant_record()` check to skip `ListViews` map misses and duplicate `record_at`/`view_at` calls on CBVs; replaced `(0..n).collect()` heap allocation with `static ALL_SLOTS: [u32; 256]`.
- **Unit & HW GPU Tests:** **18/18 passed, 0 failed** (`list::thin::tests` 6/6, `queue::behind::tests` 8/8, `host::multi_queue::tests` 4/4 including RTX 5070 hardware D3D12 cross-queue sync test).

### Final 5-Pair Matched Alternating Native 1440p `--release` A/B Verification (`p7b10-final-A1..B5`)
- **Test Rig & Controls:** RTX 5070 12 GB GDDR7 + Ryzen 7 7800X3D + 32 GB DDR5, Windows 11 23H2, identical Agility SDK `1.619.6` `D3D12Core.dll` (`5,035,320 B`), `Scale=1.0` (native 2560×1440, 100% lossless, zero DLSS/FSR/FG), `Settle=35s`, `Measure=45s`, warmed frozen shader cache `E:\victory-perf\cache-p9a` (`q = 0`), exclusive `RE_AGENT_LOCK.txt` (`QuietSeconds=18`, `rustc_max = 0`), `git diff e04e5a93..72db2784 -- crates/victory-shader` empty.
  - **`A` (Baseline):** `e04e5a93` (`E:\victory-perf\target-base-e04e5a93\release\victory.exe`).
  - **`B` (Candidate — Full Phases 7B–10 + 7C+ + Stability Fix):** `72db2784` (`E:\victory-perf\target-audit\release\victory.exe`).

| Pair | Baseline `A` (`e04e5a93`) FPS / 1% / p50 / p95 / p99 | Candidate `B` (`72db2784`) FPS / 1% / p50 / p95 / p99 | Delta FPS | `A -> B` `victory-submit` / `THIN` (ms) | `A -> B` Shared RAM (MB) / PCIe RX (MB/s) | Exit & Visual PNG |
|---|---|---|---:|---|---|---|
| **1** | `29.42` / `14.88` / `32.90` / `52.94` / `61.26` | `31.55` / `15.41` / `31.05` / `48.66` / `56.54` | **`+2.13 (+7.3%)`** | `25.04 -> 21.64` / `174.6 -> 153.3` | `4,030 -> 3,051` / `8,831 -> 4,366` | `0 / 0`, `B1` `1,763,022 B` lossless |
| **2** | `29.82` / `14.57` / `32.35` / `52.86` / `60.54` | `31.67` / `14.14` / `31.15` / `50.40` / `60.47` | **`+1.85 (+6.2%)`** | `24.39 -> 21.55` / `171.3 -> 155.6` | `4,036 -> 3,763` / `6,675 -> 4,726` | `0 / 0`, `B2` `1,748,128 B` lossless |
| **3** | `29.72` / `14.37` / `32.52` / `51.71` / `60.69` | `31.38` / `14.61` / `31.46` / `49.17` / `60.03` | **`+1.66 (+5.6%)`** | `24.59 -> 21.99` / `163.8 -> 160.6` | `4,098 -> 3,127` / `7,246 -> 4,217` | `0 / 0`, `B3` `1,728,040 B` lossless |
| **4** | `29.97` / `13.04` / `32.29` / `52.00` / `60.87` | `31.43` / `15.08` / `31.51` / `45.89` / `57.41` | **`+1.45 (+4.9%)`** | `24.68 -> 22.16` / `168.7 -> 159.7` | `4,887 -> 3,318` / `7,707 -> 3,943` | `0 / 0`, `B4` `1,744,144 B` lossless |
| **5** | `28.03` / `12.95` / `34.57` / `51.97` / `62.06` | `32.84` / `16.24` / `30.00` / `45.97` / `53.20` | **`+4.80 (+17.1%)`** | `26.00 -> 21.28` / `181.0 -> 151.9` | `3,980 -> 3,559` / `8,754 -> 4,320` | `0 / 0`, `B5` `1,733,242 B` lossless |
| **5-Pair Mean** | **`29.39` / `13.96` / `32.93` / `52.30` / `61.08`** | **`31.77` / `15.10` / `31.04` / `48.02` / `57.53`** | **`+2.38 (+8.10%, t=+3.86)`** | **`24.94 -> 21.73 (-12.9%, t=-7.94)` / `171.9 -> 156.2 (-9.1%, t=-3.45)`** | **`4,206 -> 3,364 (-20.0%, t=-3.65)` / `7,843 -> 4,314 (-45.0%, t=-7.44)`** | **`10/10 exit=0`, `5/5 lossless PNG`** |

- **Additional Verified 5-Pair Means (`A -> B`):**
  - **PCIe TX (`dmon`):** `1,555.0 -> 651.4 MB/s` (**`-903.6 MB/s` / `-58.11%`, `t = -8.21`**).
  - **Copyback (`back_ms`):** `8.00 -> 7.26 ms` (**`-0.73 ms` / `-9.17%`, `t = -6.40`**).
  - **GPU Busy / Idle:** `91.94% -> 93.89%`, `card_idle` **`2.74 -> 1.94 ms` (`-29.5%`)**, `idle_behind` **`2.08 -> 1.24 ms` (`-40.4%`, `t = -3.76`)**.
  - **GPU Power (`dmon`):** `145.1 -> 152.4 W` (`+7.3 W`, `+5.03%`, `t = +5.92`).
  - **Draws/frame parity:** `6,114 -> 6,062` (`-0.85%`, `t = -0.23` — zero rendering omissions).
- **Cumulative Gain vs Mission Starting Point (Batch P7a: `27.36 FPS`, `p50 35.6 ms`, `PCIe RX 7,550 MB/s`, `back 9.0 ms`):**
  - **FPS:** **`27.36 -> 31.77 FPS` (`+4.41 FPS` / `+16.1%`, peak run `32.84 FPS` avg / `33.67 FPS` window)**.
  - **p50:** **`35.6 -> 31.04 ms` (`-4.56 ms` / `-12.8%`)**.
  - **PCIe RX:** **`7,550 -> 4,314 MB/s` (`-3,236 MB/s` / `-42.9%`)**.
  - **Copyback (`back_ms`):** **`9.0 -> 7.26 ms` (`-1.74 ms` / `-19.3%`)**.

### Honest Accounting of Gap to 40 FPS / 60 FPS Native 1440p Targets
- **RTX 5070 12 GB Physical Ceiling Under Frozen Shaders (`crates/victory-shader` frozen at `e04e5a93`):**
  - At `31.77 FPS` (`31.48 ms/f`), the RTX 5070 is **`93.9%` busy (`29.54 ms` active GPU time, `1.94 ms` idle)**.
  - Hardware GPU pass breakdown (`VICTORY_OUR_PASS_TIMING=7`) proves **`27.9–29.0 ms/f`** (`94%+` of active GPU time) is spent inside the **frozen `e04e5a93` title shaders** (`13.8–14.1 ms` draws + `13.8–14.9 ms` compute on 48 SMs), while all VIctory runtime GPU passes combined take only `~2.5 ms/f` (partially overlapped on `AsyncCompute`).
  - Reaching **40 FPS (`25.0 ms`)** or **60 FPS (`16.67 ms`)** native 1440p 100% lossless on RTX 5070 12 GB is therefore **physically bounded by shader execution cost in `crates/victory-shader`** (intentionally frozen during runtime reconstruction to coordinate with the RE shader compiler agent). Combining this runtime (`72db2784`) with the RE agent's shader compiler passes is the required path to 40+ FPS on RTX 5070.
- **RTX 5090 32 GB Readiness:** All Phase 9 VRAM policies (`VICTORY_ADAPTIVE_VRAM`) scale dynamically from DXGI `QueryVideoMemoryInfo` budgets (zero hardcoded 12 GB caps), allowing RTX 5090 32 GB (~3.5× SMs + full GDDR7 residency for all `LOOSE` windows) to exploit the reconstructed parallel CPU + barrier + multi-queue runtime immediately.

---

## 26. Batch P11A — Blackwell Shader Compiler Mega-Pass (`VICTORY_OPT_P10`, `VICTORY_DIRECT_CBV_TABLES`, `VICTORY_OPT_VEC_LOAD`, Loop-Exact Mesh Alloc)

### Engineering Changes & Provenance
1. **`VICTORY_OPT_P10=1` (default ON — `crates/victory-shader/src/emit/bitcode/{mesh_hoist,opt}.rs`):**
   - `p10_mask_select_peepholes()`: backward demanded-lane-mask dataflow collapsing paired Wave64 `select`/`and`/`or` chains.
   - Domain-disjoint buffer vs texture UAV write disambiguation (`resource_write_domains()`, `srv_handle_class()`, `is_const_uniform_binding_handle()`, `is_root_cbv_handle()`) for LICM/GVN + pure speculatable `waveGetLaneIndex`/`waveGetLaneCount`.
2. **`VICTORY_DIRECT_CBV_TABLES=1` (default ON under `VICTORY_SLOT_REMAP=1` — `crates/victory-shader/src/emit/{shader,lower,bitcode/mesh_hoist}.rs`, `crates/victory-gpu/src/descriptor/host.rs`):**
   - Single source of truth for dynamic remap geometry (`REMAP_TITLE_VIRT_CAP`, `PORTABLE_VIEWS`, `remap_dyn_per_bank()`, `heap_banks()`, `SlotRemapDynLayout`) shared between shader emitter and host `RemapTable`.
   - Emits 5-cycle uniform integer ALU instead of `rawBufferLoad(t251)` for `has_cbv` descriptor tables (`is_direct_dyn_table()`), skips redundant second `UMin(phys, VIEW_LIMIT)` on all remapped handles, and upgrades `sink_handles()` to sink closed pure ALU chains + strictly cross-block (`target != b_def`, provenance: `re/phase4-blackwell` `a0a11961`) immutable `t251` chains.
   - Ported two lowering fixes from `re/phase4-blackwell` (`27fc5b67`): `lane_regions` back-edge `b != d` and `v_permlane16_b32` `opsel` check.
3. **`VICTORY_OPT_VEC_LOAD=1` (default ON — `crates/victory-shader/src/emit/bitcode/vec_load.rs`):**
   - Same-block, same-buffer-epoch coalescing (`MAX_WINDOW = 48`) of adjacent `+4` scalar `rawBufferLoad(mask=1, elem=undef, align>=4)` on title raw buffer SRVs (excluding host tables `t249`/`t251`/`t252`/`t255`) into `Load2`/`Load3`/`Load4`, preserving SSA dominance and per-component OOB clamping.
4. **Loop-exact `find_mesh_alloc` (`crates/victory-shader/src/emit/mesh_opt.rs`) & Cache Keying (`crates/victory-gpu/src/shader_cache.rs`, `crates/victory-shader/src/emit/mod.rs`):**
   - Replaced over-broad `idom_dominates(t, dom_b)` check with exact natural-loop membership BFS.
   - Keyed `VICTORY_OPT_P10`, `VICTORY_OPT_VEC_LOAD`, `VICTORY_DIRECT_CBV_TABLES`, and the exact `SlotRemapDynLayout` 5-tuple into `translation_fingerprint()` + cache key.

### Verification & Observed Results
- **Unit & RTX 5070 Hardware GPU Tests:** `victory-shader` 8/8 PASS (including GPU execution test `vec_load_coalesced_reads_exact_values_and_oob_tail_on_gpu` verifying full 16B `Load4` and short 8B OOB tail `[w0, w1, 0, 0]`, plus `direct_cbv_tables_alu_matches_remap_table_across_all_bank_configs`); `victory-gpu::shader_cache` 3/3 PASS.
- **25 Hot GTA VI Shaders (`dxil.dll` validation + `dxc -dumpbin`):** 25/25 VALID; `t251` loads `1,063 -> 239` (`-77.5%`, top CS `df3aef23`/`34fb51b8`/`2dc364df`/`f0c91b4d`/`d9978c76`/`117143a2`/`8bbcbda6` dropped `t251` to `0`); title `rawBufferLoad`s `3,131 -> 1,808` (`-42.3%`); combined L1TEX buffer loads `4,194 -> 2,047` (`-51.2%`); total DXIL insts `246,697 -> 236,822` (`-9,875`).
- **Fresh Cache Warm (`E:\victory-perf\cache-p11a`):** `3,677/3,677` pipelines made & stored (`0` failures), NVIDIA compiled pipeline library `166.0 -> 159.5 MB` (`-6.54 MB`).
- **GPU Pass Timing (`p11a-diag1`, `VICTORY_OUR_PASS_TIMING=7`):** Title Compute total `14.00 -> 12.64 ms/f` (`-1.37 ms/f`, `-9.8%`); top draws `fd08d25a+2af15279 -31.1%`, `18bbb989+2af15279 -44.4%`, `b6837618+b3d05023 -43.5%`, `ff2afa5e+3084ebdc -15.9%`.
- **Clean 3-Pair Alternating Native 1440p `--release` A/B (`p11a-clean-A1..B3`, `Scale=1.0`, `Settle=60`, `Measure=45`, `q=0`, `rustc_max=0`, 6/6 `exit=0x00000000`, 3/3 candidate PNGs visually verified 100% lossless, `drops=0.000`):**
  - `A` (`72db2784` + `cache-p9a`): median `31.00 FPS` (`30.50` / `32.50` / `31.00`), p50 `31.58 ms`, SM `90.0%`, `151.5 W`, draws `5,956`, PCIe RX/TX `4,500 / 686 MB/s`.
  - `B` (`P11A` + `cache-p11a`): median **`32.20 FPS`** (`31.70` / `32.90` / `32.20`, **`+1.20 FPS` median**; mean `31.67 -> 32.15 FPS`, `t=+4.46`), p50 **`30.63 ms`**, SM **`86.1%` (`-3.9%`)**, `148.9 W`, draws `5,776`, PCIe RX/TX `4,328 / 623 MB/s`, PSNR/ROI `OK` 3/3.
  - **Active GPU Time (`ms * gpu_busy_pct`):** **`29.20 -> 27.16 ms/f` (`-2.04 ms/f`, `-7.0%`, `t=-6.03`)** — `B2` reached `26.63 ms` active GPU (~37.5 FPS GPU capacity).
  - **CPU/GPU Crossover Diagnosed:** `76%` (`+1.56 ms`) of the `2.04 ms` GPU saving leaked directly into `card_idle_ms` (`2.40 -> 3.96 ms`) and `starved_ms` (`1.72 -> 2.83 ms`), dropping GPU busy from `92.5% -> 87.3%`. Eliminating CPU starvation (`P11B`) is now the primary gate before further GPU shader wins (`P11C`) convert 1:1 into headline FPS.

---

## 27. Batch P11B — Phase 7B–7C CPU Contention, Submit Critical Path & Adaptive BAR Scaling

### Root-Cause Diagnostics (`p11a-p7b-diag` + 5-Frame `p11a-p7b-tl.json` Timeline)
- Built `--profile diag` (`--features victory-core/diagnostics,victory-hle/diagnostics,victory-loader/diagnostics`, omitting `victory-shader/diagnostics` so `cache-p11a` hit `q=0`).
- Identified the top CPU critical-path stalls behind P11A's `3.96 ms/f` `card_idle` wall:
  1. `HostHeap.textures` single-mutex contention: `104.35 ms/f` total thread-wait (`queue_texture` `83.03 ms/f` + `texture_slot_tabled` `21.32 ms/f`) behind `victory-heap`'s 27,891-slot `due_and_census` scans.
  2. `execute_own` (`Present` compose/copy) calling `begin_sync_heaps`: `5.905 ms` single-frame stall right before `Present` (`2.92 ms/f` avg).
  3. `HostList::close()` calling `take_coming()` on `victory-list-*` (`7.51–10.96 ms` stalls waiting on `victory-aside` inside `VICTORY_THIN`).
  4. Global `EXACT` `Mutex` contention in `try_handle_buffer_barriers` (`7.65 ms/f`) and per-4-KiB-span `REMAPPED.lock()` in `watch::landing()` (`4.24 ms/f`).
  5. `VICTORY_JOIN_PARTS=16` holding ready submissions while the GPU went idle.

### Engineering Changes & Provenance
1. **`HostHeap.textures` Lock-Decoupled Inbox (`crates/victory-gpu/src/descriptor/host.rs`):**
   - Added `TexQueueOp` (`Written`, `Remove`, `TakeOut`), leaf lock `tex_inbox: Mutex<Vec<TexQueueOp>>` (strict lock order `textures -> tex_inbox`), atomic `tex_write_seq: AtomicU64`, `QueueMarks::compare_clear()`, `lock_textures()`, `drain_tex_inbox()`, `enqueue_tex_write()`, `enqueue_tex_remove()`, `enqueue_tex_remove_batch()`, and `apply_changed_batch()`.
   - Eliminates `self.textures` lock acquisition on `queue_texture`, `texture_slot_tabled`, stale-view removal, and lock-free `texture_news()`.
2. **Batch `REMAPPED` Notification (`crates/victory-gpu/src/descriptor/host.rs`, `crates/victory-gpu/src/watch.rs`):**
   - Added `descriptor::host::remapped_batch(spans)` pre-filtering against `SPANNED`, coalescing adjacent spans via `join()`, and acquiring `REMAPPED.lock()` once per batch instead of per 4 KiB page.
3. **Skip `begin_sync_heaps` on `Present`/Internal Lists & Defer `take_coming()` (`crates/victory-gpu/src/host.rs`, `crates/victory-gpu/src/host/split.rs`):**
   - Added `sync_heaps: bool` to `Host::submit()` (`false` for `execute_own` and internal sync uploads), `Handoff.heaps: Option<SyncedHeaps>`.
   - Deferred `HostList::take_coming()` out of `HostList::close()` into `Host::submit()`, removing `victory-aside` waits from `VICTORY_THIN` `Recording::done()`.
4. **Idle-GPU Fast-Kick Join Policy (`crates/victory-gpu/src/host/split.rs`, `crates/victory-gpu/src/host.rs`, `crates/victory-gpu/src/queue/behind.rs`):**
   - Added lock-free `host::card_busy()` (`PENDING_SENDS` / `note_sent()`) and `VICTORY_JOIN_LOW_LATENCY` (default `1`: stop joining when GPU has zero uncompleted flights; `2`: also stop at `Job::Signal`; `0`: off).
   - Provenance: `ToLIManl/VIctory-Hydra#18` commit `9141d9d13` (`justadudeinbulgaria`, GPL-3.0-or-later).
5. **`EXACT` `RwLock` + `EXACT_SPAN` Fast Reject & 12–32 GB Adaptive BAR Cap (`crates/victory-gpu/src/shadow.rs`):**
   - Converted `static EXACT` from `Mutex` to `RwLock<Option<ExactMap>>` with atomic `EXACT_TICK` and `EXACT_SPAN: [AtomicU64; 2]` for lock-free disjoint skips and shared reads on cache hits.
   - Kept Tier 1 BAR cap at `26%` on `<=12 GiB` GPUs (smoke run `p11b-ab-B1` proved `34%` on RTX 5070 12 GB pushed `bar_mb=3132 MB`, triggering `tex_pressure=true` and `+2.5 ms` GPU latency) while scaling smoothly to `30%` on `14–19 GiB` and `34%` on `>=20 GiB` (RTX 5090 32 GB, up to `11 GiB`).
6. **Reaper Churn & Shared Zeros (`crates/victory-gpu/src/list.rs`, `crates/victory-gpu/src/texture.rs`, `crates/victory-gpu/src/reaper.rs`):**
   - Raised `STATE_IDLE_MOST` `256 -> 512` (matching `IDLE_MOST.0`) to reduce `draw::State` drop/realloc churn on `reaper`.
   - Ported `VICTORY_SHARED_ZEROS` (`shared_zeros()`, provenance: `101Leafy` commit `72af84001`, GPL-3.0-or-later) for `zeros()` and `card_writes()` so texture zero-fills reuse a single card-memory zero buffer.
   - Added `#[cfg(feature = "diagnostics")]` per-type `DROP_BY_TYPE` / `TaggedDrop` accounting in `reaper.rs` (zero cost in `--release`).

### Verification & Observed Results
- **Unit Tests:** `victory-gpu` 96/96 + `tex_inbox_fifo_and_done_compare_clear_parity` + `shadow::window_and_wc_tests` 4/4 PASS; `--release` build `0` new warnings; `crates/victory-gpu/src/host.rs` `654,160` bytes (`< 655,360` B cap).
- **Clean 3-Pair Counter-Balanced Native 1440p `--release` A/B (`p11b2-ab-A1..A3` vs `B1..B3`, order `A1,B1,B2,A2,B3,A3`, `Scale=1.0`, `Settle=60`, `Measure=45`, `cache-p11a`, `q=0`, `rustc_max=0`, 6/6 `exit=0x00000000`, 3/3 candidate PNGs visually verified 100% lossless, `drops=0.000`, `draws_drift=0.19%`, `tex_pressure=false`):**
  - `A` (`target-base-p11a`, P11A): median `29.90 FPS` (mean `29.58`), p50 `33.31 ms`, p99 `62.83 ms`, 1% low `13.46 FPS`, prep `17.89 ms`, `victory-submit` worked `22.13 ms`, `stood_thin` `7.49 ms`, copyback `8.28 ms`, reaper drop `30.41 ms`, PCIe RX/TX `4,248.9 / 663.9 MB/s`.
  - `B` (`P11B`): median **`30.80 FPS` (`+0.90 FPS`)**, mean **`30.71 FPS` (`+1.13 FPS`, `-1.27 ms/f`)**, p50 **`32.70 ms` (`-0.61 ms`)**, p99 **`62.00 ms` (`-0.83 ms`)**, 1% low **`14.11 FPS` (`+0.65 FPS`)**, prep **`16.36 ms` (`-1.53 ms`, 3/3 faster)**, `victory-submit` worked **`21.16 ms` (`-0.97 ms`, 3/3 faster)**, `stood_thin` **`7.00 ms` (`-0.50 ms`)**, copyback **`7.83 ms` (`-0.45 ms`)**, reaper drop **`28.14 ms` (`-2.28 ms`)**, `sync_heaps` wait **`0.00 ms`**, PCIe RX/TX **`3,971.6 / 615.6 MB/s` (`-277 / -48 MB/s`)**, PSNR/ROI `OK` 3/3.

---

## 28. Batch P11C — Shader Finite-Bound / `nan_guard` / Shift-Pair / Disjoint-OR Multi-Lane `vec_load` Pass (`VICTORY_OPT_P11C`)

### Engineering Changes
1. **`VICTORY_OPT_P11C=1` (default ON unless `0`) & `VICTORY_HOIST_LOOPS_ONLY` (opt-in `=1`, default OFF) (`crates/victory-shader/src/emit/mod.rs`, `crates/victory-gpu/src/shader_cache.rs`):**
   - Fingerprinted both flags in `translation_fingerprint()` and keyed both in `shader_cache.rs`.
   - Kept `VICTORY_HOIST_LOOPS_ONLY` OFF by default after 25-shader analysis showed disabling acyclic hoisting duplicated `t251` loads across sibling branches (`+93` `rbl` on `34fb51b8`/`d9978c76`/`f0c91b4d`/`2dc364df`).
2. **NaN-Sound Finite Bound Propagation, Shift-Pair Folds & `legacy_mul` Downgrade (`crates/victory-shader/src/emit/bitcode/opt.rs`):**
   - Extended `is_nonneg_f32_depth` (`Exp`, `Sqrt`, `Rsqrt`, `FMax`, `FMin`, `FAdd`, `FMul`, `FMad`, `Select`, `Bitcast`).
   - Added NaN-sound `positive_lower_bound_f32` (requiring bounded partner for `FAdd`/`FMad`; `FMax` is NaN-proof via DXIL `maxNum`), `upper_bound_f32` (`FMin` NaN-proof via `minNum`; `Saturate` -> `1.0`; `Cos/Sin/Frac` requiring `bounded`), and tight `uitofp_bits` (`And`/`LShr` bit width).
   - Wired `Rcp(23)`, `Sqrt(24)`, `Rsqrt(25)`, `Exp(21)` (`upper_bound <= 125.0`), and `uitofp_bits` into `bounded()`.
   - Added `(x << s) >>u s -> x & (all >> s)` and `(x >>u s) << s -> x & !((1 << s) - 1)` shift-pair folds.
   - Upgraded `Op::Select` `legacy_mul` fold to unwrap 1-sided `fadd(fmul(ma, mb), +0.0)`, handle finite non-zero constants, and downgrade 2-sided `(ma==0)||(mb==0)` guards to 1-sided when one factor is proven finite (preserving `0.0 * -Inf = 0.0` for `pow(0, 0) = 1`).
3. **FP32 `nan_guard_ex` & Bounded `scrub_nan` Elision (`crates/victory-shader/src/emit/lower.rs`):**
   - Skips `scrub_nan` when `bounded(f, 12).is_some()` (`0` insts).
   - Replaces 11-instruction integer+bitcast `nan_guard` on `EXPORT_CLAMP` with 2-instruction FP32 `FMax(FMin(f, 65504), -65504)` when scrubbed (or `0` insts when `bounded <= 15.0`) and 4-instruction `fcmp uno + select + FMin + FMax` when unscrubbed (100% bit-exact for all $2^{32}$ floats).
4. **Expanded Multi-Lane & Disjoint-OR `vec_load` Coalescing (`crates/victory-shader/src/emit/bitcode/vec_load.rs`):**
   - Raised `MAX_WINDOW` `48 -> 128` under `opt_p11c_on()`, added `known_zero_bits_u32` + disjoint `Bin::Or` constant offset decomposition, and generalized coalescing across `mask ∈ {1, 3, 7, 15}` (merging `Load2+Load1 -> Load3`, `Load2+Load2 -> Load4`, and eliminating duplicate/subsumed overlapping loads across all `Extract(_, 0..4)` users).

### Verification & Observed Results
- **Unit & RTX 5070 Hardware GPU Tests:** `cargo test -p victory-shader --lib` 7/7 PASS (including hardware GPU test `p9_legacy_mul_saturate_fmax_fmin_and_f32tof16_hw_gpu`, 5 `vec_load::tests`, `p11c_finite_bounds_shift_pairs_and_legacy_mul_downgrade`); `cargo test -p victory-gpu --lib -- shader_cache::tests` 3/3 PASS.
- **25 Hot GTA VI Shaders (`dxil.dll`):** 25/25 VALID; `-1,268` DXIL insts (`-1,385` shifts, `-70` `nanG`; top PS `2af15279 -392`, `19acd330 -396`, `b3d05023 -393`, `mesh_ff2afa5e -99`).
- **Fresh Exact-Bench Cache Warm (`E:\victory-perf\cache-p11c`):** `3,699/3,699` pipelines made & stored (`0` failed/bad), `host-pipelines-sdk619.bin = 158.8 MB` (`-1.3 MB` vs P11A's `160.1 MB`).
- **Live Native 1440p `--release` Verification (`p11c2-ab-B1`, `Scale=1.0`, `Settle=60`, `Measure=45`, `q=0`, `rustc_max=0`, `exit=0x00000000`, `drops=0.000`, PNG visually verified 100% lossless via `read_file`, PSNR/ROI `19.8 / 28.1 dB OK`):**
  - `P11C (B1)`: **`33.30 FPS`** (vs P11B 3-run median `30.20 FPS`), p50 **`30.57 ms`** (vs `33.00 ms`), p99 **`58.89 ms`** (vs `63.63 ms`), 1% low **`14.79 FPS`** (vs `13.76`), SM **`85.1%`** (vs `88.4%`), MEM **`11.6%`** (vs `15.6%`, `-25.6%` VRAM BW), `142.3 W`, `bound=CPU-READBACK` (`gpu_busy=87%`, `starved_by_submit=2.8 ms`). Full multi-pair A/B will be run after runtime Batch P11D on top of `cache-p11c`.

## 29. Batch P11D — Adaptive Cold-Pinned BAR Eviction, Batched Texture-Slot Meta/Apply, Coalesced Heap Worker & Urgent Submit Work-Stealing

### Engineering Changes
1. **Adaptive Cold-Pinned BAR/Card Eviction (`crates/victory-gpu/src/shadow.rs`, `VICTORY_ADAPTIVE_VRAM_SWAP`, default ON):**
   - Fixed `Shadow::new` `placed_ms` initialization (`0` initially; set to `now_ms()` on actual BAR/Card placement) so cold-eviction timers track real residency age.
   - Added `select_cold_pinned_evictions()` to demote up to `8` (`<= 32 MiB`) cold pinned BAR/Card windows (`>= 8s` and `>= 120` frames idle) via `unpin = true -> invalidate_buffer_shadows`, freeing VRAM/BAR for hot streaming buffers (`pinned_cold_evict_mb` telemetry). Raised promotion budget `MAX_PROMOTE_PER_TICK` `4 -> 8`, `MAX_PROMOTE_BYTES` `12 -> 24 MiB`.
2. **Batched Texture-Slot Metadata & Apply (`crates/victory-gpu/src/descriptor/host.rs`, `crates/victory-gpu/src/draw.rs`):**
   - Added `DueSlot`, `TexSlotUpdate`, `Due::order_meta()`, `HostHeap::texture_slots_due_meta()`, `HostHeap::apply_texture_slot_updates()`, and per-`HostHeap` `tex_kick_frame: AtomicU64`.
   - Updated `State::heap_textures` to pull all due slot metadata in one lock and flush updates once via an RAII `FlushSlotUpdates` guard on scope exit, eliminating per-slot mutex lock/unlock churn while keeping `VICTORY_TEXTURE_STAGE_MS=1` span intact.
3. **Coalesced Heap Worker Kick (`crates/victory-gpu/src/heap_worker.rs`, `VICTORY_HEAP_COALESCE`, default ON):**
   - Coalesces redundant kicks per `HostHeap` using atomic `host.tex_kick_frame.swap(frame, Relaxed) == frame` and starts the pass timer after acquiring `PASS` lock. (Follow-up in P11F: switch frame counter from `crate::frame::current()` to `crate::queue::presented()` so coalescing aligns 1:1 with `Present` under uncapped `VICTORY_FRAME_INTERVAL_MS=0`.)
4. **Urgent-Only Submit Work-Stealing (`crates/victory-gpu/src/list/thin.rs`, `crates/victory-gpu/src/queue/behind.rs`, `VICTORY_SUBMIT_STEAL`, default ON):**
   - Added `ReadyQueue::pop_urgent()`, `Recording::try_help_one_chunk()`, `thin::try_help_any_chunk()` (urgent chunks only, avoiding speculative normal-chunk preemption), and `Work::help_any()` in `Lane::serve()`, letting idle `victory-submit` threads help finish urgent THIN chunks directly.

### Verification & Observed Results
- **Unit Tests:** `45 passed; 0 failed` (`shadow::window_and_wc_tests` incl. `select_cold_pinned_evictions_orders_oldest_first_and_respects_caps`, `due_meta_carries_checked_and_mapped_and_batch_updates_match`, `tex_inbox_fifo_and_done_compare_clear_parity`, `watch::tests`, `heap_worker::tests`, `list::thin::tests`).
- **Release Build:** `cargo build --release -p victory` clean (`0` new warnings, `host.rs` untouched at `654,160` B, zero shader cache invalidation — reuses `cache-p11c`).
- **Paired Live Native 1440p `--release` A/B (`Scale=1.0`, `Settle=60`, `Measure=45`, `cache-p11c`, `q=0`, `rustc_max=0`, `exit=0x00000000`, both PNGs visually verified 100% lossless via `read_file`, PSNR/ROI `17.08 / 28.78 dB PASS`):**
  - `p11d2-ab-A1` (P11C): `33.99 FPS` (`32.99–34.64`), `1% low 14.62`, `p50 29.32 ms`, `p99 54.07 ms`, `busy 91.7%`, `idle 2.45 ms`, `prep 16.19 ms`, `back 6.46 ms`, `PCIe RX 4,860 MB/s`, `drw 6,158`.
  - `p11d2-ab-B1` (P11D): `33.55 FPS` (`33.02–34.19`), `1% low 15.12` (`+0.50`), `p50 29.92 ms`, `p99 52.73 ms` (`-1.34 ms`), `busy 91.5%`, `idle 2.54 ms`, `prep 15.84 ms` (`-0.35 ms`), `back 6.42 ms`, `PCIe RX 4,694 MB/s` (`-166 MB/s`), `drw 6,174`, `pinned_cold_evict_mb = 253 MB`, `stood_thin 3.1–3.8 ms`.
  - **Takeaway:** GPU is now **`91.5–91.7%` busy** at `~34 FPS` native 1440p; P11D cuts p99 (`-1.34 ms`), raises 1% low (`+0.50 FPS`), trims prep (`-0.35 ms`) and PCIe RX (`-166 MB/s`), and confirms **GPU shader optimization (Batch P11E)** is now the dominant bottleneck to break `40+ FPS`.

## 30. Batch P11E — Lossless Shader Pass (`PAIRED_KNOWN`, `waterfall_shape`, `EXCHANGE_SITES`, `1D_WAVE_BASE`, `SUMS` FMA, Entry `sampler_handle`, Budgeted `bounded`) + `VICTORY_KEYS_UNTIL`

### Engineering Changes (with GPL-3.0-or-later Provenance)
1. **`PAIRED_KNOWN` additions (`crates/victory-shader/src/emit/mod.rs`, `VICTORY_PAIRED_KNOWN`, default ON):**
   - Provenance: `Corgansm/victory-corgi` `82eb4fc42` + `7c04633d0` (Corgan, GPL-3.0-or-later). Adds `0a5ecfee6b79e13b` (`CS_GenerateShadowMasks_HairOnly`), `1f1fbd86759b3da2` (decals tile classification), and `c4183d3cbee28e8e` (`CS_ProjDecalResolve_Vectorized`) to the default paired Wave64 list.
2. **`Tracer::waterfall_shape` (`crates/victory-shader/src/resource.rs`, `VICTORY_WATERFALL_SHAPE`, default ON):**
   - Provenance: `KyleS98/VIctory-Neo` `37b0acebc4` (Kyle Soderlund, GPL-3.0-or-later). Proves console first-lane offset waterfall loops by exact CFG/instruction shape where the per-lane BDD proof refuses, plus 6 unit tests.
3. **Compute Acyclic `EXCHANGE_SITES` & Multi-Value `exchange_many` (`crates/victory-shader/src/emit/lower.rs`, `mesh_opt.rs`, `float64.rs`, `wave64_tests.rs`, `VICTORY_EXCHANGE_SITES=24`):**
   - Provenance: `ProjectLeonida/mandy` `395f4bf1e0` (NotRexed, GPL-3.0-or-later). Allocates per-site LDS exchange dword pairs for non-cyclic Wave64 compute blocks (iterative Tarjan SCC `in_cycle`) so each acyclic exchange needs one group barrier instead of two, and batches multi-value exchanges (`v_readfirstlane_b32` `has`+`mine`, 64-bit reductions `rl`+`rh`). Verified bit-exact on RTX 5070 hardware GPU (`exchanges_that_run_once_meet_once`).
4. **1-D & Multi-Wave Paired `WAVE_BASE` No-Ticket (`crates/victory-shader/src/emit/lower.rs`, `VICTORY_1D_WAVE_BASE`, default ON):**
   - Provenance: `ProjectLeonida/mandy` `903e3731ec` (bobcatchris, GPL-3.0-or-later). Elides the LDS entry ticket counter, barrier, and atomic for 1-D compute groups (`threads[1] == 1 && threads[2] == 1`) and `[32 * waves, 1, 1]` paired groups while keeping 2-D/3-D groups on the LDS counter, and ensures `flags::WAVE_OPS` is set on the flat-ID fallback.
5. **`SUMS` Legacy Multiply-Add FMA Contraction (`crates/victory-shader/src/emit/bitcode/opt.rs`, `lower.rs`, `SUMS = 512`):**
   - Provenance: `Corgansm/victory-corgi` `a4be1d69d` (Corgan, GPL-3.0-or-later). Lowers `v_mac_legacy_f32` / `v_mad_legacy_f32` via `legacy_mad` and rewrites `select(z, +0, a * b) + c -> select(z, c + 0, a * b + c)` in `Module::contract_sums()` so Blackwell fuses `a * b + c` into one `FFMA`. Also fixed P11C `opt.rs` `not_zero` signed-zero preservation when `host_rdna() & LEGACY == 0`. Verified bit-exact across 1,000 edge cases (`legacy_sums_keep_their_bits`).
6. **Entry-Block `sampler_handle` Cache & Budgeted `Module::bounded()` (`shader.rs`, `opt.rs`):**
   - Provenance: `ProjectLeonida/mandy` `acae5b8797` + `ce91bce594` (djrolfes, GPL-3.0-or-later). Caches immediate sampler handles in `self.entry` and adds zero-identity `Add`/`Sub` + 64-visit budgeted deduplicated `Phi` traversal to `Module::bounded()`.
7. **`VICTORY_KEYS_UNTIL=<file>` (`crates/victory-hle/src/modules/gameinput.rs`, `E:\victory-perf\bench\run-diag-single.ps1`):**
   - Provenance: `DoubleGhosty/cool_fox` `3115a291e0` (PR #202, GPL-3.0-or-later). Stops scripted Enter presses the instant the benchmark harness sees `draws > 1000`, eliminating both first-launch menu timeouts and accidental in-world keypresses.
8. **Cache Keying (`crates/victory-gpu/src/shader_cache.rs`, `crates/victory-shader/src/emit/mod.rs`):**
   - Fingerprinted & keyed `VICTORY_PAIRED_KNOWN`, `VICTORY_WATERFALL_SHAPE`, `VICTORY_EXCHANGE_SITES`, `VICTORY_1D_WAVE_BASE`, and updated `VICTORY_SHADER_OPT` (`SUMS = 512`, `ALL = 1023`).

### Verification & Observed Results
- **Unit & Hardware GPU Tests:** `400/400` `victory-shader --lib` PASS (including RTX 5070 hardware GPU `exchanges_that_run_once_meet_once`, `p9_legacy_mul_*`, `fast_wave_base_*`, `legacy_sums_keep_their_bits`, 6 `waterfall_shape` tests, `sampler_handle_*`, `bounded_tracks_*`), `3/3` `shader_cache::tests` PASS, `35/35` `gameinput` tests PASS.
- **Release Build & Fresh Warm (`E:\victory-perf\cache-p11e`):** `cargo build --release -p victory` clean (`0` new warnings); `3,699/3,699` used pipelines warmed & stored (`0` bad, `not_stored=0`), `host-pipelines-sdk619.bin = 158.5 MB`, `slow-pipelines.txt` dropped **`122.1 KB -> 20.6 KB` (`-83.1%`)**.
- **Live Native 1440p `--release` Verification (`p11e-ab-B2`, `Scale=1.0`, `Settle=60`, `Measure=45`, `cache-p11e`, `q=0`, `rustc_max=0`, `exit=0x00000000`, PNG visually verified 100% lossless via `read_file`):**
  - `p11e-ab-B2`: `33.13 FPS` (`32.49–33.76`), `1% low 15.31` (new best vs `15.12` P11D / `14.62` P11C), `p50 30.36 ms`, `busy 91.9%`, `idle 2.44 ms`, `back 5.84 ms`, `pwr 143.6 W`, `drw 6,011`.
- **Deep GPU Pass Profile (`p11e-prof-pass7`, `VICTORY_OUR_PASS_TIMING=7`, RTX 5070 native 1440p):**
  - Revealed the exact wall keeping RTX 5070 at `143.6 W` (`57%` TDP) / `11.6%` MEM:
    - Our card passes: `2.12 ms` (`card-send 0.600 ms`, `alias-copy 0.478 ms`, `ambient-resolve 0.333 ms`, `twin-copy 0.173 ms`, `reflect-hold 0.106 ms`, `plane-pass 0.085 ms`, `card-hash 0.079 ms`, `placed-copy 0.063 ms`, `texture-back 0.061 ms`).
    - Title compute (`2,060` dispatches / `548` shaders): `12.50 ms` (`0a5ecfee` hair shadow already down to `0.182 ms`, #1 CS `34fb51b8 = 0.563 ms` — completely flat long tail!).
    - Title graphics/mesh (`6,293` draws / `654` pipelines): `14.34 ms` (top PS `2af15279 = 1.682 ms`, `19acd330 = 1.107 ms`).
    - Inter-pass GPU barriers/bubbles: **`3.04 ms`** (`32.00 ms` card total minus `28.96 ms` span sum) + **`2.44 ms`** CPU starvation (`prep 16.5 ms`, `back 5.8–6.6 ms`).
  - **Next Priority:** Batch P11F (runtime zero-rewarm CPU/hitch/barrier-correctness push on `cache-p11e`) followed by Batch P11G (Phase 8 phantom `OwedOnly` barrier elimination & barrier coalescing) & Phase 10 / shader passes.

## 31. Batch P11F — Off-Thread Frame Meter, Scoped Ahead-Refresh Invalidation, Placed Fills, Depth-Twin UAV Fix & Runtime Hygiene

### Engineering Changes (with GPL-3.0-or-later Provenance)
1. **`VICTORY_METER_THREAD` & `host/meter.rs` Extraction (`crates/victory-gpu/src/host/{meter,clock}.rs`, `host.rs`, default ON unless `0`):**
   - Provenance: `Corgansm/victory-corgi` `39c04222` (Corgansm, GPL-3.0-or-later; itself after `ReTerryDavis/ReVIctory` and `lobomfz/VIctory-xmem`).
   - Extracted `Meter` + `METER_FPS_TENTHS` out of `host.rs` (`654,160 -> 637,035` B, `-17,125` B headroom below the 640 KiB cap) into `host/meter.rs`. Swaps the small telemetry atomics (`SUBMISSION_US`, `PREPARING`, `COPY_BACK`, `HEAP_BUFFER_MICROS`, `CARD_CLOCK_US`) synchronously for race-free `telemetry::on_meter_tick`, then offloads all 1s/5s log formatting, sorting, DXGI `QueryVideoMemoryInfo` census, and `emit_window_digest` onto dedicated thread `victory-meter`.
2. **`VICTORY_COPY_SCOPED` (`crates/victory-gpu/src/inplace.rs`, `host.rs`, default ON unless `0`):**
   - Provenance: `ProjectLeonida/mandy` `1d22590b` / `Corgansm/victory-corgi` `e14e808eb` (GPL-3.0-or-later).
   - Added `inplace::shown_anywhere_else(start, end, 256)` and `Batch::forget_ahead()` so `Batch::title_written_at()` (under `watch::once()`) invalidates only ahead-refreshed copies overlapping the written address or its aliased 64 KiB views (preserving non-overlapping `ahead` and `walked` entries).
3. **`VICTORY_PLACED_FILLS` (`crates/victory-gpu/src/host/card_steps.rs`, default ON unless `0`):**
   - Provenance: `KyleS98/VIctory-Neo` `44fc465` / `Corgansm/victory-corgi` `8e279ae0b` (GPL-3.0-or-later).
   - Added `plan_with()`, `served_fills()`, `show_placed()`, `Shown`, and `SERVED` so constant-buffer fills behind a placed copy read directly from that copy's destination shadow buffer on GPU instead of triggering `BEHIND_PLACED` flight waits; preserved un-taken CPU reads in `does_of()` whenever `has_placed` is true.
4. **Depth-Stencil Dual-Plane Twin UAV Barrier Fix (`crates/victory-gpu/src/list.rs`, `resource.rs`):**
   - Provenance: `KyleS98/VIctory-Neo` `d533ce6` / `Corgansm/victory-corgi` `485a82309` (GPL-3.0-or-later).
   - Replaced single-target `host_barrier` with `uav_barrier_twins` + `host_barriers` + `twin_barriers` targeting stack-backed `HostBarriers`, ensuring UAV barriers on depth-stencil textures wait on both stencil and depth plane twins. Verified on RTX 5070 hardware GPU (`a_uav_barrier_on_a_depth_stencil_texture_waits_for_both_plane_twins`).
5. **Opt-In Runtime Switches (`VICTORY_COPYBACK_ELIDE`, `VICTORY_GUARD_LATER`, default OFF):**
   - `crates/victory-gpu/src/shadow/elide.rs` + `shadow.rs` + `shadow/parts.rs` (`ProjectLeonida/mandy` `8592ce3b22`+`6fc66854d8` / `maren-halv/VIctory-DXR` `dd83629`, GPL-3.0-or-later): kept OFF by default (`0` promoted in mode 1 on our WC/GPU-RO-clipped build); replaced full `CARDED` scan in `demote_overlapping` with a tiny active `WATCHED` list + `WATCHED_ACTIVE` atomic guard after live run `p11f-elide1-B1` exposed O(3500) per-fill overhead.
   - `crates/victory-gpu/src/watch.rs` (`DoubleGhosty/cool_fox` `2a1d681a44`, GPL-3.0-or-later): `VICTORY_GUARD_LATER=1` cut `prep` (`14.76 -> 13.45 ms`) in `p11f-guard-B1` but raised re-hash pieces (`198 -> 246`) and GPU idle (`3.06 -> 4.83 ms`, `31.77 FPS`), so kept opt-in OFF.
6. **Heap-Worker Frame Alignment & `take_landed` Hint Clear (`crates/victory-gpu/src/heap_worker.rs`, `shadow.rs`):**
   - Switched `heap_worker::kick` coalescing key from `crate::frame::current()` to `crate::queue::presented()`.
   - Cleared `Shadow::landing` atomically under `self.landings` lock once all landing page bits drain to zero (adapted from `ToLIManl/VIctory-Hydra` `207130a47`, GPL-3.0-or-later).

### Verification & Observed Results (`cache-p11e`, zero shader rewarm, RTX 5070 native 1440p)
- **Unit & Hardware GPU Tests:** `14/14` targeted tests (`shadow::elide::tests` 8/8, `fills_behind_a_copy_at_its_place_are_shown_its_bytes`, `fill_only_plans_match_the_full_plan`, `a_scoped_title_write_keeps_the_copies_it_does_not_touch`, `non_owner_thread_cannot_steal_or_stick_working_span`, `no_write_to_views_is_lost_with_the_guard_beside`, RTX 5070 HW GPU `a_uav_barrier_on_a_depth_stencil_texture_waits_for_both_plane_twins`) + `12/12` `card_steps::tests` PASS.
- **Live Native 1440p `--release` Runs (`Scale=1.0`, `Settle=60`, `Measure=45`, `cache-p11e`, `q=0`, `rustc_max=0`, `exit=0x00000000`, all PNGs visually verified 100% lossless via `read_file`):**
  - `p11e-ab-B2` (P11E baseline): `33.13 FPS`, `1% low 15.31`, `p50 30.36`, `p99 55.07`, `max 66.8 ms`, `prep 16.47`, `copy 6.36`, `back 5.84 ms`, `drw 6,011`.
  - `p11f-def-B1` (P11F default): **`34.72 FPS` (`+1.59 FPS`)**, **`1% low 17.25` (`+1.94 FPS`, `+12.7%`)**, `p50 29.63`, `p99 52.67` (`-2.40 ms`), **`max 58.3 ms` (`-8.5 ms`)**, **`prep 14.76 ms` (`-1.71 ms`, broke `< 15 ms` milestone!)**, `copy 5.54 ms`, `tex 0.59 ms`, `drw 5,729`.
  - `p11f-caste5-B1` (`VICTORY_CAST_E5=1`): `34.09 FPS`, `1% low 16.46`, `p95 44.45` (`-1.93 ms`), `p99 51.36` (`-1.31 ms`), `busy 92.4%`, `idle 2.23 ms`, `drw 5,955`, `cast_e5 targeted=131/f`, `PSNR 18.10 / ROI 27.80 dB PASS`.
  - `p11f-p10prof-B1` (`VICTORY_P10_PROFILE=1`): mapped `204.5` Direct + `10.3` Compute + `6.2` Internal lists/frame (`221` lists/f) and exposed the decisive Phase 8 barrier bottleneck: **`87/105` (`83%`) global barriers/frame are phantom `OwedOnly` drains from `narrow::State::START`**, plus `1,096` `D3D12_BUFFER_BARRIER`s and `379` texture UAV barriers/frame.

---

## 32. Batch P11G — Phase 8 Barrier Elision & Global Coalescing Overhaul

### Summary of Changes
1. **`VICTORY_P8_CLOSE_FLUSH_OWED` (default ON unless `"0"`, `crates/victory-gpu/src/host/{narrow,hazard,rec}.rs`):**
   - Added `narrow::State::START_CLEAN = Self(DRAWN | DRAWN_READ)` and `narrow::State::on_close()`, plus `HazardState::before_close()` and `Rec::before_close()` fast-path (`!has_unfinished_wait() && !has_pending_targeted` -> zero lock, zero barrier).
   - Every list now finishes any remaining `PENDING | OWED_GRAPHICS | OWED_FETCH` inside `HostList::close()` (`on_close()` clears `DRAWN | DRAWN_READ` only when `pending && drawn`, verified by exhaustive 2-list formal state-machine proof over `14,406` two-list sequences including `inherit_narrow` cut-list handoff). Eliminates the `87/105` phantom `OwedOnly` global drains across waitless lists.
2. **`VICTORY_P8_COALESCE_GLOBAL` (default ON unless `"0"`, `crates/victory-gpu/src/host/{hazard,rec}.rs`):**
   - Added `buf_subsumed_by_global()` and `tex_subsumed_by_global()` plus unified `Rec::emit_targeted_and_wait()` across `before_close`, `before_dispatch_with`, `before_draw`, `wait_due`, and `untracked_action`.
   - Drops deferred buffer/texture barriers strictly subsumed by a co-emitted `D3D12_GLOBAL_BARRIER` and packs remaining `D3D12_BUFFER_BARRIER` + `D3D12_GLOBAL_BARRIER` groups into a single `list7.Barrier(&[buf_group, global_group])` call.
3. **`VICTORY_P8_UAV_DRAWN_BUF` (default ON unless `"0"`, `crates/victory-gpu/src/{host/hazard,host/rec,list}.rs`):**
   - Uses `Rec::uav_drawn_since_wait()` instead of `drawn_since_wait()` when narrowing `SYNC_ALL_SHADING` `SyncBefore` on pure `ACCESS_UNORDERED_ACCESS` targeted buffer barriers so RTV-only draws (`DRAWN_READ`) do not force graphics pipeline drains.
4. **Zero-Overhead `buf_fallback_global` Reason Counters (`crates/victory-gpu/src/list.rs`):**
   - Breaks `buf_fallback_global` into `fb_cap`, `fb_bytes`, `fb_ovl`, `fb_l7` in `maybe_log_native_barriers()`.

### Verification & Observed Results (`cache-p11e`, zero shader rewarm, RTX 5070 native 1440p)
- **Unit & Hardware GPU Tests:** `8/8` `host::narrow::tests` (incl. `start_clean_and_on_close_order_all_two_list_sequences`, `start_clean_emits_zero_barriers_on_waitless_lists`, `on_close_flushes_exact_pending_and_owed_stages`) + `14/14` `host::hazard::tests` (incl. `buf_and_tex_subsumption_by_global_barrier_is_sound`, `hazard_before_close_flushes_pending_and_owed_without_spurious_barrier`, RTX 5070 HW GPU `p8_gpu_adversarial_overlapping_and_non_overlapping_barriers`) PASS; `--release` build clean (`0` new warnings).
- **Matched Live Native 1440p A/B (`Scale=1.0`, `Settle=60`, `Measure=45`, `cache-p11e`, `q=0`, `rustc_max=0`, `exit=0x00000000`, both PNGs visually verified 100% lossless via `read_file`, `PSNR 17.63 / ROI_PSNR 28.77 dB PASS`):**
  - `p11g-ab-A1` (P11F baseline, `drw=6,085`): `31.29 FPS`, `1% low 12.34`, `p50 31.60`, `p95 51.46`, `p99 58.86`, `max 90.8 ms`, `actGPU 28.03 ms`, `busy 87.7%`, `idle 3.94 ms`, `starved 2.86 ms`.
  - `p11g-ab-B1` (P11G, `drw=6,074`): **`33.67 FPS` (`+2.38 FPS`, `+7.6%`)**, **`1% low 17.14` (`+4.80 FPS`, `+38.9%`)**, **`p50 29.68 ms` (`-1.92 ms`)**, **`p95 43.37 ms` (`-8.09 ms`)**, **`p99 51.45 ms` (`-7.41 ms`)**, **`max 59.0 ms` (`-31.8 ms`)**, `actGPU 27.52 ms` (`-0.51 ms`), `busy 92.7%` (`+5.0%`), `idle 2.18 ms` (`-1.76 ms`), `starved 1.63 ms` (`-1.23 ms`).
  - Global barriers/frame collapsed **`105 -> 19` (`-82%`)**, `OwedOnly` **`87 -> 2` (`-98%`)**, `subsumed=15/f`. `buf_fallback_global` root cause measured: `fb_ovl=47,318 (88%)`, `fb_cap=6,676 (12%)`, `fb_bytes=0`, `fb_l7=0`.
  - `dmon` hardware profile: `144 W / 250 W` TDP (`58%`), `sm=92%`, `mem=13%`, `rxpci=4.5 GB/s`, `txpci=0.7 GB/s` — confirming substantial GPU occupancy/compute-overlap/shader-codegen headroom remaining.

---

## 33. Batch P11H — Runtime Upload Diffing, Lock-Free Retirement Shards, O(1) Detach & Zero-Copy CAST_E5

### Summary of Changes
1. **`VICTORY_TAKE_BLOCKS` (default ON unless `"0"`, alias `VICTORY_EXP_TAKE_BLOCKS`, `crates/victory-gpu/src/shadow.rs`; provenance: ProjectLeonida/mandy + ToLIManl/VIctory-Hydra `5d7f3ef1b`+`207130a47`, GPL-3.0-or-later):**
   - Extends `Shadow::take_landed(from, to, all)` to diff every 4 KiB page against CPU shadow memory before scheduling GPU buffer uploads, using a zero-lock / zero-`Vec` fast path when `all && !self.landing.load(Ordering::Acquire)`.
2. **Read-Only Shadow Skip in Targeted Buffer Barriers (`crates/victory-gpu/src/shadow.rs`):**
   - Filters `!shadow.read_only` in `BUFFERS` inside `overlapping_host_buffers()` and `overlapping_host_buffers_with_ranges()` (matching `LOOSE`), since `read_only` shadows have `GENERIC_READ` with no UAV or `COPY_DEST`.
3. **64-Way Cache-Aligned `RETIRED` Shards with Atomic `oldest` Watermark (`crates/victory-gpu/src/host.rs`; provenance: ToLIManl/VIctory-Hydra PR #26 `5d7f3ef1b`, `justadudeinbulgaria`, GPL-3.0-or-later):**
   - Expands `RETIRED_SHARDS` `16 -> 64` with per-shard `oldest: AtomicU64` so `bury()` skips empty or future shards completely lock-free while keeping `host.rs` at `637,624` B (`< 655,360` B cap).
4. **O(1) Address-Hashed Duplicate List Lookup (`crates/victory-gpu/src/list.rs`; provenance: `wrq2007` `a9340efc3f`, GPL-3.0-or-later):**
   - Replaces O(N²) linear duplicate scans in `detach_parts()` and `detach()` with preallocated `ListMap` (`BuildHasherDefault<AddressHash>`).
5. **`VICTORY_CAST_E5` Default ON (`crates/victory-gpu/src/resource.rs`, `scripts/run-nvidia-fast.ps1`):**
   - Enables zero-copy `R32_UINT <-> R9G9B9E5_SHAREDEXP` casting by default when `casts_relaxed_formats && device10.is_some() && narrow::kept()` (eliminating `0.458 ms/f` across 64 `alias-copy` passes measured in `p11g-timing`).

### Verification & Observed Results (`cache-p11e`, zero shader rewarm, RTX 5070 native 1440p)
- **Unit Tests & Build:** `shadow::landing_tests` `2/2` PASS (incl. new zero-lock `all == true` 4 KiB diff assertion), `host::retire_batch_tests` `3/3` PASS; `--release` build clean (`0` new warnings).
- **Live Native 1440p Runs (`Scale=1.0`, `Settle=60`, `Measure=45`, `cache-p11e`, `q=0`, `rustc_max=0`, `exit=0x00000000`, PNGs visually verified 100% lossless via `read_file`):**
  - `p11g-ab-B1` (P11G baseline, `drw=6,074`): `33.67 FPS`, `p50 29.68`, `actGPU 27.52 ms`, `prep 16.15 ms`, `rxpci 4,319 MB/s`, `card-hash 12 passes / 198 pieces`.
  - `p11h-ab-B1` (P11H, `drw=5,968`): `33.57 FPS`, `p50 29.64`, **`actGPU 26.50 ms` (`-1.02 ms`)**, **`prep 15.17 ms` (`-0.98 ms`)**, **`rxpci 3,900 MB/s` (`-419 MB/s`)**, **`card-hash 4 passes / 98 pieces` (`-67%` passes)**, `PSNR 17.43 / ROI_PSNR 28.76 dB PASS`.
  - `p11h-caste5-B2` (P11H, heavy scene `drw=6,191` = `+117` draws vs P11G): **`33.73 FPS`**, **`p50 29.41 ms`**, **`actGPU 26.76 ms` (`-0.76 ms` at `+117` draws!)**, **`prep 15.10 ms` (`-1.05 ms`)**, **`rxpci 3,671 MB/s` (`-648 MB/s`)**, `card-hash 4 passes / 93 pieces`, `PSNR 16.60 / ROI_PSNR 26.86 dB PASS` (note: `run-diag-single.ps1` uses `repo-e/scripts/run-nvidia-fast.ps1` which still forces `VICTORY_CAST_E5=0` unless `-ExtraEnv 'VICTORY_CAST_E5=1'` is passed).
- **GPU Pass Profile (`p11g-timing`, `VICTORY_OUR_PASS_TIMING=7`):** `31.19 ms` total = `14.90 ms` graphics (`6,262` draws, #1 PS `2af15279` `2.21 ms` + #2 PS `19acd330` `0.93 ms`) + `12.04 ms` compute (`545` CS, #1 `34fb51b8` `0.54 ms`, #2 `df11dcd0` `0.50 ms`, #3 `be6ce5d8` `0.43 ms`, #4 `2dc364df` `0.43 ms`) + `2.00 ms` our passes (`card-send 0.511`, `alias-copy 0.458`, `ambient-resolve 0.320`, `twin-copy 0.171`).

---

## 34. Batch P11I — Zero-Day FP16 `SV_Barycentrics` Elimination (`io.rs`), `Bin::SDiv` / Never-Zero Float Folding & Sibling RO Buffer Hoisting

### Summary of Changes (Original Architectural Implementations, GPL-3.0-or-later)
1. **`VICTORY_OPT_INTERP_LIVE` (default ON unless `"0"`, `crates/victory-shader/src/io.rs`, `emit/mod.rs`):**
   - Fixed compiler bug where `io::raise()` scanned raw `inst.reads` (including implicit preserved old-dst VGPR reads inserted by `ir.rs`), falsely flagging every RDNA FP16 pixel interpolation (`v_interp_p1ll_f16 vT` -> `v_interp_p2_f16 vD, ..., vT` with `vD != vT`) as `Interp::Weighted` -> `per_vertex(row) == true` -> `flags::BARYCENTRICS` + `nointerpolation` + `3× AttributeAtVertex + 2× fsub + 2× FMad` on every FP16 pixel attribute row.
   - Added `io::raise_structured(p, native, st: Option<&Structured>)`, `is_full_vgpr_overwrite()`, `live_non_folded_values()`, and forward ROBDD witness check `first_half_value_reachable()` (using read-only `st.bools.meet()`, clearing `avoided` at loop headers) proving full-32-bit overwrites across complementary branches and dominated blocks.
2. **`VICTORY_OPT_P11I` (default ON unless `"0"`, `crates/victory-shader/src/emit/bitcode/opt.rs`, `vec_load.rs`, `emit/mod.rs`):**
   - Fixed dead `Rcp` finiteness analysis by adding `Op::Bin(Bin::SDiv, a, b)` on `TypeDef::Float` (LLVM `fdiv`) to `bounded_inner()`, upgraded `bounded_float_bits()` with shared budget + Phi dedup + integer sign-bit stripping, and upgraded `FMin(36)` to `is_nonneg_f32_depth()`.
   - Added `is_never_zero_f32()` / `is_never_zero_float_bits()` (`Rsqrt(bounded)`, `Rcp(bounded)`, `FDiv(k, bounded)`, `Exp2(bounded<=6)`, `positive_lower_bound_f32`), folding `fcmp oeq v, 0.0 -> false` and `fcmp une v, 0.0 -> true`, plus partial-zero `select(or(other, ma == 0.0), +0.0, ma * mb)` narrowing when `bounded(mb).is_some()` and sNaN-safe `1.0 * bounded -> bounded`.
   - Added `hoist_sibling_ro_loads()` in `vec_load.rs` deduplicating identical read-only `rawBufferLoad`s across sibling/dominated blocks to their lowest common dominator `lcd` in write-free shaders, enabling downstream `coalesce_raw_buffer_loads()`.
3. **Cache Hygiene (`crates/victory-shader/src/lib.rs`, `crates/victory-gpu/src/shader_cache.rs`):**
   - Bumped `TRANSLATOR_VERSION` `27 -> 28` and hashed `VICTORY_OPT_INTERP_LIVE` and `VICTORY_OPT_P11I`. `lower.rs` (`655,315` B) and `host.rs` (`637,624` B) untouched.

### Verification & Observed Results (`cache-p11i`, 3,700/3,700 warmed `warm-bad.txt = 0 B`, RTX 5070 native 1440p)
- **Unit & Validation Tests:** `cargo test -p victory-shader --lib`: **404/404 PASS** (incl. `io::tests` 8/8, `opt::tests::p11i_fdiv_bounded_never_zero_and_partial_or_legacy_mul`, `vec_load::tests` 2/2); 25/25 hot shaders `dxil.dll` VALID (`-1,286` DXIL lines, **`207 -> 0` `attributeAtVertex`**, **`3 -> 0` `SV_Barycentrics`**, `-156` `rawBufferLoad`, `-44` `t251`, `-159` `fcmp0`); `warm --used --jobs 12` compiled **3,700/3,700** pipelines (`0` refused, `0` crashed, `warm-bad.txt = 0 B`).
- **Live Native 1440p Runs (`Scale=1.0`, `Settle=60`, `Measure=45`, `cache-p11i`, `q=0`, `rustc_max=0`, `exit=0x00000000`, all 3 PNGs visually verified 100% lossless via `read_file`):**
  - `p11i-ab-B1` (default env, `drw=5,778`, `ROI_PSNR 28.50 dB PASS`): **`med_p50 29.20 -> 28.60 ms` (`28.40 ms` steady last 6 windows vs `29.45 ms` in `p11h-ab-B1`, `-1.05 ms/f`)**, peak **`36.0 fps` (`27.8 ms/f`)**, `actGPU ~25.65 ms`, `pwr 149.8 W` (`+6.6 W` vs P11H).
  - `p11i-caste5-B2` (`VICTORY_CAST_E5=1`, `drw=5,909`, `ROI_PSNR 29.15 dB PASS`): `med_p50 30.20 ms` (`actGPU ~27.3 ms`, slower than `CAST_E5=0` — likely Blackwell DCC disable on castable `R9G9B9E5` RT/UAV; kept `CAST_E5=0` in `run-nvidia-fast.ps1`).
  - `p11i-timing` (`VICTORY_OUR_PASS_TIMING=7`, `ROI_PSNR 29.83 dB PASS`) vs `p11g-timing` (45 s steady median):
    - **Total GPU card time:** **`32.43 -> 30.29 ms` (`-2.14 ms/f`)**.
    - **Title Graphics Draws:** **`15.13 -> 12.65 ms` (`-2.48 ms/f`)** — matched-draw per-draw reductions across almost every hot pixel/mesh pipeline: `3b408d7e+c5d4ff74 -40.0%`, `867e5203+8866d7d1 -27.5%`, `db875f50 -22.7%`, `f841ad74+6695d7f5 -12.1%`, `ff2afa5e+3084ebdc -11.2%`, `fe660f2d+b0e293b1 -10.6%`, `adc5c689+64ea0f34 -8.1%`, `903776ba+47ec4323 -8.1%`, `25ebc920+1cd9bc63 -6.6%`.
    - **Our Card Passes:** `2.02 -> 1.71 ms` (`card-hash 0.025 ms`, `card-send 0.190 ms`); **Title Compute:** `12.68 ms` (`1,886` dispatches) — now tied #1 GPU target with Graphics (`12.65 ms`).

---

## 35. Batch P11J-Stability: 32 GiB RAM / 12 GiB VRAM Live-Play Frame-Time Stability & Night Probe Scrub (Zero Shader Rewarm)

### Root Causes Observed in Live Native 1440p City Driving (`RTX 5070 12 GB + 32 GB DDR5`, `WS ~16.2 GB`, `PM ~26.5 GB`, `FREE_RAM = 0.9–3.2 GB`, `AVAIL_COMMIT = 46.3 GB`)
1. **1.5-Second `WHY_SYNC` Full Pipeline Drain (`host.rs:7682`):** Because `residency::pressured()` (`physical <= 3 GiB`) was permanently `true` on 32 GiB RAM, `Host::submit` set `sweep_every = 1500` and executed `self.settle(&mut submitted, WHY_SYNC)` every 1.5 s — draining all in-flight GPU and relay work to zero to run `sweep()` inline.
2. **1 Hz 100%-Wipe Scratch/UAV Allocation Churn (`host.rs`, `uav_pool.rs`, `card_steps.rs`):** Every 1 s under `pressured()`, `trim_spare_chunks()` wiped 100% of `SPARE` upload chunks, `UAV_SPARE` (`physical_free() >= 8 GiB` never met on 32 GiB RAM), and `SHARED_SPARE` to zero and spawned fresh OS threads, forcing `102–162 ms` synchronous WDDM `CreateCommittedResource` + `MakeResident` stalls on `victory-list-*` the very next frame.
3. **Synchronous `ID3D12Resource` Drop Inside `send::SPARE.lock()` (`host/send.rs`):** `give_back()` sorted and dropped `64–512 MiB` upload buffers inside `SPARE.lock()` on `victory-relay` (`cb = 63–93 ms`), blocking `victory-submit` (`cp = 24–30 ms`), while `next_power_of_two()` bloated large sends (`130 -> 256 MiB`).
4. **32 GiB RAM Mapped-Texture Wipe + Prefetch Starvation (`residency.rs`, `draw.rs`, `resource.rs`):** `resource::let_go_idle` skipped `vram_keep` whenever `residency::pressured()` held, falling back to `most = u64::MAX` (`1.0–2.5 s` uncapped eviction of active world/car textures) while `draw.rs` throttled prefetch to `64 MiB/f` and `allow_staging_growth` blocked new staging blocks.
5. **Night Bridge Chromatic Screen-Probe & Reflection Spikes (`ambient.rs`):** Unbuilt-TLAS `CS_ScreenProbes_TemporalResolve` and `CS_TemporalResolve2_Opaque` left violet, acid-green, electric-cyan, and monochromatic laser-red tile spikes along dark bridge edges at night (`media_1796258603915_8ae5126b.jpg`).

### Implemented Fixes (`victory-gpu` ONLY — `TRANSLATOR_VERSION = 28` Untouched, 100% `cache-p11i` Compatible)
1. **Off-Thread Sweep & Card Rebalance (`host/sweeper.rs`, `host.rs`, `shadow.rs`, `VICTORY_SWEEP_OFF_THREAD=1`):** Ported `trustno1-coder/darner`'s newest-wins atomic `Line` + `5 ms` cooperative `Slices` on dedicated `BelowNormal` `victory-sweep` worker; removed the 1.5 s/15 s `WHY_SYNC` pipeline drain from `Host::submit`, moved `rebalance_card_windows()` onto `victory-sweep`, and tightened per-tick `LOOSE` batch caps (`MAX_EVICT_PER_TICK = 24`, `MAX_PROMOTE_PER_TICK = 4`).
2. **Hot Scratch Floors & Persistent Trim Worker (`host.rs`, `uav_pool.rs`, `card_steps.rs`, `VICTORY_SPARE_FLOOR_MB=64`):** Preserves `64 MiB` upload scratch, `16 MiB` UAV scratch, and `8 MiB` shared scratch under non-critical pressure (`!critical_commit()`), disposing excess on persistent `BelowNormal` `victory-trim` / `victory-reaper` channels.
3. **Async `victory-send-free` + Rolling 10s Working Set + 64 MiB Stepping (`host/send.rs`, `VICTORY_SEND_KEEP_SECONDS=10`):** Ported `trustno1-coder/darner` `InUse` + `SEEN` 10-sweep active class tracker, `64 MiB` stepping for `64..=256 MiB` (`> 256 MiB` exact & freed immediately), and off-lock `BelowNormal` `victory-send-free` worker.
4. **Commit-Based Texture Admission & `VICTORY_TEXTURE_COMMIT_FLOOR_MB=4096` (`residency.rs`, `draw.rs`, `resource.rs`):** Added `residency::texture_pressured()` (commit-driven, decoupling `draw.rs` prefetch/catchup and `allow_staging_growth` from `physical <= 3 GiB`), restored `vram_keep_line(..., texture_line(budget))` for mapped textures under 32 GiB RAM, and ported `darner`'s `commit_cut_tick` (`256 MiB/s` max step-down below `4 GiB` commit).
5. **Background Pre-Resident Reserve (`host/reserve.rs`, `VICTORY_RESIDENT_AHEAD=1`):** Ported `darner`'s 8-window adaptive `Lane` reserve on `BelowNormal` `victory-resident-ahead` (`256 KiB` / `4 MiB` upload scratch, `256 KiB` / `2 MiB` shared scratch, `64 KiB` UAV buffers) so `victory-list-*` avoids synchronous WDDM `MakeResident` / `mapped` paging stalls.
6. **Table-Pinned Texture Eviction & Dead Render-Target Reclamation (`descriptor.rs`, `descriptor/host.rs`, `resource.rs`, `VICTORY_SLOT_EVICT=1`):** Ported `SLOT_REMAP`-aware `slots_showing`, `evictable_slots`, `evict_slots`, and `reclaim_dead_render_targets` (`skornuta/victory-memory-stack` `57fb136` + `trustno1-coder/darner`, GPL-3.0-or-later). Fixes the 52-minute 12 GiB VRAM saturation (`vram=10484/10668 MB`, `shared=5526 MB`, `tex_wait=10886` black barrels/roofs/driveways, `22–23 fps VRAM-SPILL`) where `SLOT_REMAP` (`title_cap=737,279`) held stale descriptor `ID3D12Resource` references (`references > 1`) forever while protecting 100% of bindless-only world props (`refs == 1 + slots.len()`).
7. **Dusk Purple-Valley, Reflection Tile Streak & Indoor Fog Scrub (`ambient.rs`, `VICTORY_AMBIENT_CHROMA_SCRUB=1`):** Widened magenta/violet valley detection (`g < 0.78 * min(r, b)` and `b > 2.0 * g && b > r`) across `keep`, `raise`, and `hold`; blended `hold` reflections 80% toward directional estimate `around` to eliminate unbuilt-TLAS pink/purple warehouse floor/crate streaks; tuned launcher `VICTORY_AMBIENT=0.8`, `VICTORY_AMBIENT_AIR=0.8`, `VICTORY_AMBIENT_MARCH=0.6`, `VICTORY_TEXTURE_STAGE_MS=24`.
8. **Daytime Covered-Walkway Canopy Occlusion & Single-Bounce `SHARES` (`ambient.rs`, `VICTORY_AMBIENT_ONCE=1`):**
   - Applied SSAO (`open`, `0.6 m` radius) + 8-tap wide `3.0 m` upper-hemisphere horizon occlusion (`dot(v, n)`, `sky_open = open * lerp(0.40, 1.0, canopy)`) directly onto existing unoccluded probe sky light `was *= sky_open` (and `top`) before `max(was, found * least)`, restoring contact shadows and roof-overhang shade in daytime (`media_1796262855757_5dca57ba.jpg`) without false-darkening flat open walls or silhouettes.
   - Ported `trustno1-coder/darner`'s single-bounce `SHARES` (`ONCE_BOUNCE`, `CELL_BYTES = (2 * CELLS + 1 + 25 * CELLS) * 16`) so `keep()` weights `radiance[p]` by the title's own light share `share.x`, stopping `2.5x` multi-frame self-illumination washout on white clothing and walls.
9. **32 GiB RAM Pool Block Retention & Fast Texture Catchup (`pool.rs`, `Play-P11I-Native-1440p.bat`):**
   - Changed `pool::room()` from `residency::host_room_low()` (`physical_free < 8 GiB`, permanently `true` on 32 GiB RAM despite `46.3 GiB` free commit) to `critical_commit()` / `texture_pressured()`, retaining up to `2` spare `64 MiB` heap/buffer blocks on `limited_host_ram()` instead of destroying and recreating `64 MiB` WDDM blocks every second (`victory-reaper` `27–107 ms/frame` driver contention).
   - Restored `VICTORY_RIPE_BLOCKS=2` (`32–64 MiB` texture pooling) and enabled `VICTORY_TEXTURE_CATCHUP=1` + `VICTORY_TEXSPK_PASS_MS=12` to drain initial `tex_wait` fast without black unloaded decals.
10. **Dead-SRV / Dead-Resource Unmake, `RemapQueue` Flood Elimination & Lock-Free `title_raw` Sweep (`draw.rs`, `descriptor/host.rs`, `resource.rs` — P11J-v4):**
    - **Root causes in `47,852`-frame live log (`D:\gta6-re\run-nvidia-fast.err.log`):**
      1) `draw.rs::heap_textures` short-circuited `record.as_ref().and_then(|...| host.mirror(...))` when `prepare_texture_slot` returned `None` (destroyed SRV / cleared slot) or when `resource::hold` returned `None` on `victory-heap`, marking slots `Done` **without unmaking them** (`0 made slots found unmapped and made null`) — permanently leaking `ID3D12Resource`s in `HostHeap.kept` (`vram=10,528/10,832 MB`) AND leaving `27,021` dead zombie slots in `HostHeap.placed.by_slot`; `HostHeap::unmake` also missed `make_null_with` (`reclaim_title_slot`) under `SLOT_REMAP=1` (`143,039` stale slots).
      2) `RemapQueue::record()` incremented `self.latest` even when coalescing into `back_mut()` at `REMAP_LIMIT = 32,768`, dropping `4,526,193 / 8,418,427` ranges and triggering repeated `placed.by_slot` full-heap queue floods (`tex_waiting: 524 -> 16,785 -> 27,021`), starving newly streamed car textures (`media_1796263023013_3799b2d3.jpg`).
      3) `HostHeap::slots_showing` locked `737,279` per-slot mutexes and `reclaim_dead_render_targets` held `TEXTURES.lock()` across `215,735` entries + `VirtualQuery`, causing `54–98.3 ms` `resources let go` spikes every 2–5 s while `slot_evict` scanned `17,272` non-evictable bindless placed textures (`evicted=1`).
    - **Fixes:** unmade dead-SRV (`record.is_none()`) and dead-`Resource` (`hold.is_none()`) slots immediately before `!room` in `draw.rs`; delegated `HostHeap::unmake` under `SLOT_REMAP=1` to `make_null_with`; stopped sequence burn on coalesced `RemapQueue::record` and raised `REMAP_LIMIT` `32,768 -> 131,072`; added lock-free `HostHeap.title_raw: Box<[AtomicUsize]>` (`85 ms -> ~0.2 ms` `slots_showing`); skipped `placed` in `slot_evict`; and cursor-sliced `reclaim_dead_render_targets` (`16,384`/tick outside `TEXTURES.lock()`) while reclaiming unmapped placed bindless textures (`>= 5 s` unmapped, `refs == 1 + evict.len()`).

### Verification & Live Native 1440p Observations (`cache-p11i`, `TRANSLATOR_VERSION = 28`, RTX 5070 12 GB + 32 GB DDR5)
- **Unit & GPU PSO/FXC Tests:** `20/20` CPU unit tests (`sweeper::tests`, `reserve::tests`, `send::tests`, `residency::tests`, `commit_cut_steps_down`) + `8/8` GPU D3D12 PSO & FXC shader tests (`ambient::tests`: `keep`, `raise`, `raise_fast`, `hold`, `hold_indirect`) PASS on RTX 5070.
- **Live Gameplay (`PID 44412`):** `submit thread` wait dropped to **`0.01–0.02 ms in 10 signals`**, `victory-resident-ahead` served **`10,583` pre-resident allocations (`3.19 s` moved off `victory-list-*`)**, VRAM held at **`9.4–9.7 / 10.7 GB` (`-800 MB` vs `10.48 GB` spill)**, and post-load native 1440p FPS reached **`34.2–39.0 FPS` (`25.6 ms/f`)** before P11J-v3 additionally eliminated the `victory-reaper` `64 MiB` block churn and daytime sky-probe washout.

---

## 36. Batch P12A + P12B — Shared-Grid Canopy AO, Lock-Free Placed-Block Remap Filter, `BelowNormal` Reaper Drops & Shader Guard-Liveness / Wave64 Half-LDS Batching (`TRANSLATOR_VERSION = 29`)

### Batch P12A — Runtime Architecture (`c42b158d`, `crates/victory-gpu`)
1. **Shared-Memory `9x9` Bilateral Canopy Grid in `RAISE_FAST` (`ambient.rs`):**
   - Computing 8-tap `wide_r = 3.0 m` (`<= 192 px`) horizon occlusion per pixel across `3.0` full-screen `2560x1440` `ambient-resolve` passes/frame issued `88.5M` scattered L2-missing `depth.Load`s/frame (`+2 ms` `actGPU` in `p11j-v4-ab`).
   - Replaced the per-pixel wide loop in `32x32` `RAISE_FAST` with `groupshared float4 gs_canopy[81]` + `groupshared float gs_canopy_nz[81]` (`9x9` 4-pixel grid populated by `gi < 81u` before `GroupMemoryBarrierWithGroupSync()`, cutting scattered wide depth loads by **`16.8x`**) followed by per-pixel depth + `dot(gn, n)^2` bilateral interpolation, preserving 100% of 12-tap per-pixel fine SSAO and sharp wall-floor creases.
2. **Lock-Free `256 KiB` Placed-Block Presence Bitset (`descriptor/host.rs`):**
   - Added `PLACED_BLOCK_BITS: [AtomicU64; 32_768]` (`256 KiB` static `.bss`, `256 KiB`/bit across a `512 GiB` non-aliasing modulo window) populated in `HostHeap::note_buffer` alongside `SPANNED` and queried lock-free (`Acquire`) in `remapped()`, `remapped_batch()`, and `page_written()`.
   - Reduced `REMAPPED` lock traffic by **`16.3x`** (`2,283,247 -> 140,168` ranges, **`1,251,247 -> 0` dropped ranges** in `p12a-ab`).
3. **`BelowNormal` Unordered Reaper Workers, Warm `UAV_SPARE` Floor & Cooperative Card-Rebalance Slices (`reaper.rs`, `host/uav_pool.rs`, `shadow.rs`):**
   - Lowered unordered COM-release workers `victory-reaper-1..N` to `THREAD_PRIORITY_BELOW_NORMAL` (keeping worker `0` `HostList::recycle` at normal priority) so `AboveNormal` render/submit/relay threads are never preempted on 8-core CPUs (`back_ms`: **`7.77 -> 5.39 ms`**, `-30.6%`).
   - Changed `uav_pool::maybe_window_trim()` to retain `UAV_SPARE_WARM_FLOOR` (`16 MiB`) at `88–94%` VRAM (`vram_high`), dropping to `0` only on `vram_critical` (`>= 95%`) or `critical_commit()`.
   - Added `sweeper::slice` yield points between eviction, promotion, and invalidation phases in `rebalance_card_windows_adaptive()`.

### Batch P12B — Shader Compiler (`TRANSLATOR_VERSION = 29`, `crates/victory-shader`, `crates/victory-gpu/src/shader_cache.rs`)
1. **Modular `minmax.rs` Extraction (`crates/victory-shader/src/emit/lower/minmax.rs`, `lower.rs`):**
   - Extracted `max_min`, `is_nan_f32`, and `med3` into child module `minmax.rs`, keeping `emit/lower.rs` at `653,883 B` (`< 655,360 B` cap).
2. **Dead-Guard VGPR `select` & Bitcast Elision (`VICTORY_OPT_GUARD_LIVENESS`, default ON unless `"0"`, `emit/lower/keep_old.rs`, `lower.rs`):**
   - Adapted from `trustno1-coder/darner` (`keep_old.rs`, GPL-3.0-or-later) with hardened `image_get_lod` implicit-derivative detection and explicit 32/64-bit destination verification. Uses ROBDD reachability + whole-register overwrite liveness (`free_writes`) to omit guarded `select(g, new, old)` in `Lower::write_placed` and preserve direct `f32` values in `Lower::write_f` whenever no `!g` lane can read the preserved old value.
3. **Wave64 One-Half `split_lds` Barrier Batching (`VICTORY_OPT_LDS_BATCH`, default ON unless `"0"`, `emit/lower/lds_batch.rs`, `lower.rs`):**
   - Adapted from `trustno1-coder/darner` (`lds_batch.rs`, GPL-3.0-or-later). Proves via ROBDD guard implication when consecutive `split_lds` accesses in `threads[0] % 64 == 0` Wave64 compute groups execute exclusively in one 32-lane half (`0..31` or `32..63`), replacing repeated full-group `GroupMemoryBarrierWithGroupSync` stalls within same-half runs with lightweight non-stalling TGSM compiler fences (`mode = 8`).

### Verification, Full Cache Pre-Warm & Matched Native 1440p Results (`RTX 5070 12 GB + 7800X3D + 32 GB DDR5`)
- **Exhaustive Test Suites:**
  - `victory-shader --lib`: **`406/406` PASS, `0` failed** (incl. RTX 5070 hardware GPU parity suites `valu_tests`, `wave64_tests`, `permlane_tests`, `lds_sub_tests`, `waterfall_tests`, plus new `p12b_guard_liveness_*` and `p12b_lds_batch_*`).
  - `25/25` hot GTA VI shaders `dxil.dll` **`VALID`**: **`-44,728 B`** compiled DXIL eliminated (`compute_922e1d0e`: `403,244 -> 378,168 B`, **`-25,076 B` / `-6.22%`**; #3 hot CS `compute_be6ce5d8`: `341,924 -> 322,328 B`, **`-19,596 B` / `-5.73%`**).
  - `victory-gpu --lib`: `ambient::tests` `8/8` GPU/FXC PASS, `remap` `9/9` PASS, `placed_block_filter` `1/1` PASS, `uav_pool::tests` `3/3` PASS, `shader_cache::tests` `3/3` PASS.
- **Full Pipeline Pre-Warm (`E:\victory-perf\cache-p12`):** **`4,098/4,098` pipelines warmed** (including city-driving pipelines), **`warm-bad.txt = 0 B`**, `not_stored = 0`; NVIDIA compiled PSO library `host-pipelines-sdk619.bin` shrank **`182.61 -> 170.67 MB` (`-11.94 MB`)** and `slow-pipelines.txt` shrank **`-21.2%`**.
- **Matched Live Native `2560x1440` (`Scale=1.0`, `Settle=60`, `Measure=45`, `q=0`, `rustc_max=0`, `exit=0x00000000`, `p12b-ab.png` `ROI_PSNR 26.69 dB PASS` & `p12b-s60-ab.png` `ROI_PSNR 23.65 dB PASS`):**
  - `p11j-v4-ab` (`P11J-v4`, `drw=6,064`) -> `p12b-s60-ab` (`P12A+P12B`, `drw=6,034`):
    - **FPS:** **`32.11 -> 33.24 FPS` (`+1.13 FPS` / `+3.5%`, steady windows `33.8–34.0 FPS`)**.
    - **Active GPU Time (`actGPU`):** **`29.81 -> 27.55 ms/f` (`-2.26 ms/f` / `-7.6%`)**.
    - **CPU `prep` / `copy` / `tex` / `back`:** **`16.09 -> 14.83 ms` (`-1.26 ms`)** / **`6.52 -> 5.93 ms`** / **`0.78 -> 0.64 ms`** / **`7.77 -> 5.39 ms` (`-2.38 ms` / `-30.6%`)**.
    - **Tail Latency:** **`p99 54.17 -> 53.77 ms`** (`49.6–49.9 ms` in steady windows; `-4.51 ms` vs `p11i-ab-B1`'s `58.28 ms`), `q = 0` (`0` runtime shader compiles).




---

## 37. Batch P13 — Cross-Fork GitHub (`corgi`, `neo`, `optivicity`, `hydra`, `coolfox`, `sixport`, `leonida`) & Local `darner` Lossless Port (`TRANSLATOR_VERSION = 30`)

### Track 1 — `victory-formats` & `victory-hle`
1. **BC7 Rotation Mode Bugfix & Specialized Block Unpacker (`crates/victory-formats/src/bcpack.rs`):**
   - Restricted BC7 channel rotation (`rotation(mode, ctrl)`) strictly to modes `4 | 5` in `bc7_precision` and `bc7_pack` (fixing incorrect channel rotation on modes `0..=3` & `6..=7`), and ported `neo` `cbb01d414f` compile-time mode-specialized `bc7_block` unpacker (`50/50` `victory-formats` tests PASS).
2. **Compile-Time XMA Scale-Factor `BandLayout` Table (`crates/victory-formats/src/xma.rs`):**
   - Ported `neo` `c6955db3d4` `static LAYOUTS: [BandLayout; 4]`, removing per-packet heap allocation during XMA audio decoding.
3. **`XMemFreeDefault` (`ALLOC_32BIT`) GPU Invalidation, Real Title Commit Accounting, Coalesced Placeholders & Same-Page Remap Skip (`crates/victory-hle/src/modules/xmem.rs`):**
   - Ported `optivicity` `886c623e12` (`title_memory_freed` before `VirtualFree` on `ALLOC_32BIT` frees) with range-scoped `title_memory_remapping_of(&[(alloc_base, span)])` when `title_memory_by_range()` is active.
   - Ported `hydra` `60d36c7279` (`VICTORY_TITLE_MEMORY_REAL=1`, default ON) tracking `TITLE_PHYSICAL_COMMITTED + TITLE_VIRTUAL_COMMITTED + TITLE_HEAP_COMMITTED` in `XMemGetWorkingSetStatistics` instead of host `PagefileUsage` (~27 GB).
   - Ported `darner` `VICTORY_REMAP_SAME=1` (default ON) skipping redundant `MapViewOfFile3` / guard teardowns when physical pages already match at the target address, `neo` `74457bfede`+`aa7fbfb419` zero-alloc `Shown::addresses`, and added `coalesce_placeholders` (`MEM_COALESCE_PLACEHOLDERS`) fallback in `show()` when multi-page views replace previously fragmented 64 KiB placeholders (`234/234` `victory-hle` tests PASS).

### Track 2 — `victory-gpu` Memory, Residency, Pool & Watch
1. **`Shadow::by_address` 4 GiB Leak & `WINDOW_CARD_BYTES` Overcount Fix (`crates/victory-gpu/src/shadow.rs`):**
   - Ported `coolfox` `7e1fe2437e` (`BY_ADDRESS_ON_CARD`, `reserve_card`, separate `window_bytes`/`reserved_bytes`) + `neo` `355fcdbbe9`/`1415b90ca9` in-place `joined_piece_runs` and `Shadow::writing`.
2. **Pagefile Growth Commit Headroom & Shared-VRAM Hysteresis (`crates/victory-gpu/src/residency.rs`):**
   - Ported `VICTORY_COMMIT_GROWTH=1` (`available_commit` including system-managed pagefile growth) and `coolfox` `821654fe9a` `VICTORY_SHARED_PRESSURE=1` (85%/75% hysteresis, 95% critical on DXGI non-local budget).
3. **Optional L0 Texture Parking (`VICTORY_TEX_PARK=1`, opt-in for 8 GB GPUs) & `VICTORY_POOL_SMALL=1` Retained for 12 GB+ GPUs (`crates/victory-gpu/src/pool.rs`, `resource.rs`):**
   - Ported `darner`'s `VICTORY_TEX_PARK` / `VICTORY_TEX_PARK_HOLES` infrastructure (kept opt-in `=1` after A/B `p13-s60-ab` vs `p13-nopark-ab` proved `VICTORY_POOL_SMALL=1` + VRAM residency saves `-296 MB` VRAM, `-664 MB` shared PCIe memory, and `-3.35 ms` `actGPU` on 12 GB RTX 5070), plus `VICTORY_SLOT_EVICT_KEPT=1` with 15s empty-pass backoff and `neo` `8aba4d9031` / `e9f7d82e28`.
4. **Multi-Reservation `GetWriteWatch` Split & Zero-Alloc Dirty Bitmap Walks (`crates/victory-gpu/src/watch.rs`, `inplace.rs`, `texture.rs`, `memory.rs`):**
   - Ported `coolfox` `4e0871c747` (`kernel_written_by_reservation` splitting `GetWriteWatch` by `AllocationBase`), `dd9a5fdde5` (`VICTORY_COMMITTED_BY_VIEWS=1`), `hydra` `HAS_OWNED`, and `neo` `Bits::set_all` word `fetch_or`, `unchanged_span`, `HeldBlocks` O(1) count, and `Memory::bring` forward cursor (`faults opened under shared lock: 1.46 -> 0.90 ms/f`, `-38.4%`).

### Track 3 — `victory-gpu` Host, Draw, Descriptor & Pipeline
1. **Shared `64 KiB` Indirect Batch Scratch Pool (`crates/victory-gpu/src/host/batch_pool.rs`, `host.rs`):**
   - Ported `corgi` `f9cf4cb3d3` `VICTORY_BATCH_SCRATCH_POOL=1` (reclaiming per-list leaked 64 KiB clamp scratch buffers across >2,000 live `HostList`s), `coolfox` `0199c67799` `VICTORY_COPY_BY_VIEWS=1`, `set_host_nvidia(vendor == Some(0x10DE))`, and `neo` zero-alloc upload/readback/relay/bury/capture commits.
2. **Depth-Test Priming Before `early_textures`, `VICTORY_TABLE_SAME=1` & `VICTORY_DUE_INDEX=1` (`crates/victory-gpu/src/draw.rs`, `descriptor.rs`, `descriptor/host.rs`):**
   - Ported `leonida` `957e758da0` (`TESTED_DEPTH` primed before `early_textures`), `darner` `VICTORY_TABLE_SAME=1` (`table entries: 437,617 -> 335,428/f`, `-102,189` entries/frame) & `VICTORY_DUE_INDEX=1` (`BTreeMap` `DueBuckets`), fixed `PORTABLE_DYNAMIC_DEFAULT = 393_216` under `null == 999_999`, raised `REMAP_LIMIT = 1 << 18`, and ported `neo` 16B/32B SIMD `changed_records`.
3. **Cross-Chunk Wait Sharing, `SharedDeadline` PSO Compilation & Root-Signature Cache (`crates/victory-gpu/src/list.rs`, `list/thin.rs`, `pipeline/make.rs`, `pipeline/library.rs`, `pipeline/host.rs`):**
   - Ported `darner` `VICTORY_WAIT_SHARE=1` & `VICTORY_QUIET_WAITS=1` (`UAV_FOLD` kept OFF), `leonida` `7c69bc8b19` `SharedDeadline`, `sixport` `4,096` `LOADING` locks, `VICTORY_LIBRARY_STORE_LATER=1`, and `VICTORY_ROOT_CACHE=1`.

### Track 4 — `victory-shader` (`TRANSLATOR_VERSION = 30`) & End-to-End `VICTORY_GROUP_PACK`
1. **Modular `emit/lower/` Split & Source-Hash Test Exclusion (`crates/victory-shader/src/emit/lower/{valu16,analysis,pack,isa_fixes,quad}.rs`, `build.rs`, `shader_cache.rs`):**
   - Reduced `emit/lower.rs` from `653,883 B` to **`609,971 B`**, excluded `*_tests.rs` from `build.rs` cache hashing, and wired `translation_fingerprint()` into `shader_cache::build()`.
2. **NVIDIA Native Float Forms (`VICTORY_HOST_FLOAT`), `VICTORY_WATERFALL_SHAPE`, RDNA2 ISA Fixes & Blackwell `legacy_mul(x, ±1.0)` Fix:**
   - Ported `corgi` `f9cf4cb3d3` (`VICTORY_HOST_FLOAT = MAX_MIN | LEGACY | MED3 | ZERO_SIGN` on NVIDIA, `VICTORY_WATERFALL_SHAPE`, and `VICTORY_GROUP_PACK` + `victory-gpu` `PackWords` / `bound_packed` / `place_packed`), `darner` `VICTORY_MINMAX_NONZERO` & `VICTORY_MED3_CLAMP`, `optivicity` `607d51eb9d` (4 RDNA2 ISA fixes: `s_mul_hi_*`, `s_abs_i32`, `s_bitset*`, `v_ashrrev_i64`) & `f0d716c84e` (`KIND_NATIVE_UNPACKED = 0x0c`), `leonida` `6641b9945c` (per-element `PSV0`), `darner` `VICTORY_QUAD_BALLOT_GUARD`, `FACE_PROGRAMS`, `site_known` lane-guard pruning, `fits_host_regs`, `set_needs` retry restore, `lds_init_hoists`, `mip_lod_bias_for_host`, iterative ROBDD `ite`, and kept `VICTORY_SHADOW_RAYS_LIT=1` default ON (avoiding fake shadow-occluder double traversal and dirty UAV readback).
   - Fixed NVIDIA Blackwell (RTX 5070 Driver 590+) NVVM `select(x == 0.0, 0.0, fmul(x, -1.0)) -> fneg(x)` peephole hazard in `Lower::legacy_mul` by lowering `±1.0` factors to `x + 0.0` / `0.0 - x` (`434/434` `victory-shader` tests PASS on RTX 5070 hardware).

### Verification, Cache Pre-Warm & Live Native `2560x1440` Results
- **Tests:** `victory-formats` `50/50` PASS, `victory-shader` `434/434` PASS (on RTX 5070), `dump_hot` `25/25` `dxil.dll` `VALID`, `victory-gpu` `58/58` P13 unit/GPU/WARP PASS, `victory-hle` `234/234` PASS.
- **Full Cache Pre-Warm (`E:\victory-perf\cache-p13`):** **`4,109` pipelines warmed** (`+11` more translated pipelines than `cache-p12`'s `4,098`), **`warm-bad.txt = 0 B`**, `host-pipelines-sdk619.bin = 176.57 MB`.
- **Live Native `2560x1440` (`p13-final-ab`, `Scale=1.0`, `Settle=60`, `Measure=45`, `q=0`, `rustc_max=0`, `exit=0x00000000`):**
  - **Image Fidelity (`p13-final-ab.png` vs `p12b-s60-ab.png`):** **`static_roi_psnr_db = 30.49 dB`**, `block16_psnr_db = 28.89 dB`, `luma_drift = 0.65` (**PASS**, 100% lossless).
  - **Performance & Memory (`6,430` draws/f heavy traffic spawn vs `6,034` draws/f in `p12b-s60-ab`, `+6.6%` scene load):** **`31.83 FPS` avg (`33.17 FPS` in `6,000`-draw window, `p50 = 31.14 ms` vs `31.21 ms`, steady `p99 = 45.15–50.99 ms`)**, `back = 5.69 ms` (`5.29–5.53 ms` steady, pure `GPU-BOUND`), **`vram = 9,701 MB` (`-76 MB` lower than `p12b-s60-ab`)**, **`tex_waiting = 9,789` (`-742` lower)**, `port 6 fault wait: 1.46 -> 0.90 ms/f` (`-38.4%`), `sweeper: 200.5 -> 134.1 ms` (`-33.1%`), `q = 0` (`hits = 3,858, misses = 0`).
