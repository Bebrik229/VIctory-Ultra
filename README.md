# VIctory-Ultra (P13 Release | Translator v30)

High-performance, lossless Xbox Series X/S runtime & RDNA2-to-DirectX 12 (DXIL SM 6.9) translator for Windows x64, built on [VIctory](CREDITS.md) under GPL-3.0-or-later.

> **Zero Game Assets Policy:** This repository contains **zero** game files, executables, shader containers, screenshots, or title dumps. Every commit is enforced by `cargo xtask policy` (see [docs/asset-policy.md](docs/asset-policy.md)). Users supply their own Xbox Series title directory at runtime.

---

## Quick Start (Players — Prebuilt Portable Release)

1. **Direct 1-Click Downloads (`v1.0.0-p13`):**
   - [**Download `VIctory-GTA6-Emulator-P13.zip` (Full All-in-One Bundle — 96 MB)**](https://github.com/Bebrik229/VIctory-Ultra/raw/release-assets/VIctory-GTA6-Emulator-P13.zip) — includes `victory.exe`, DirectX 12 Agility SDK `1.619.6`, NVIDIA Streamline `2.14.16` (DLSS SR + Multi-FrameGen `2X–4X`), AMD FidelityFX DX12 (FSR `3.1` + FSR `3` FG), and `4,109` early-pipeline hashes.
   - [**Download `VIctory-Ultra-P13-Portable.zip` (Lite Bundle — 9.35 MB)**](https://github.com/Bebrik229/VIctory-Ultra/raw/release-assets/VIctory-Ultra-P13-Portable.zip) — includes `victory.exe`, Agility SDK `1.619.6`, `4,109` early-pipeline hashes, and auto-fetch scripts for optional DLSS/FSR SDKs.
   - *(See [**Release v1.0.0-p13**](https://github.com/Bebrik229/VIctory-Ultra/releases/tag/v1.0.0-p13) for SHA-256 checksums.)*
2. Extract `VIctory-Emulator` **inside** or **next to** your title folder (`game_scarlett_master_nowd.exe` / `game_scarlett_master.exe`).
3. Double-click one of the included launchers (run as a normal user, **not** Administrator):
   - **`Play-GTA6-1440p-Native.bat`** — Reference lossless `2560x1440` Series X (`Scale = 1.0`, no upscaling, no FrameGen).
   - **`Play-GTA6-1080p-Native.bat`** — Lossless `1920x1080` Series X (`Scale = 1.0`).
   - **`Play-GTA6-1440p-Native-FG2X.bat`** — Native `2560x1440` + `2X` Frame Generation (auto-selects DLSS FG on RTX 40/50 or FSR 3 FG on RTX 20/30 & AMD Radeon).
   - **`Play-GTA6-1440p-DLSS-Quality-FG4X.bat`** — High-refresh preset (`DLSS Quality` + `4X` Multi-Frame Generation on RTX 50-series; auto-adapts to `2X` on RTX 40 or `FSR 3.1 + FSR FG 2X` on AMD).
   - **`Warm-Shaders-Only.bat`** — Offline multi-process PSO pre-compiler (`victory.exe warm --used`) for post-driver-update rebuilds.

---

## Measured Benchmarks (Waves P1–P13)

**Test System:** AMD Ryzen 7 7800X3D (8C/16T) · NVIDIA GeForce RTX 5070 12 GB (Driver `32.0.16.2101` / `621.01`) · 32 GB DDR5-6000 · Windows 11 Pro (`22631`)

| Mode / Configuration | Console & Resolution | Measured Performance | Stability & Fidelity Notes |
|---|---|---|---|
| **True Native 1440p (Open World)** | `Series X`, `2560x1440`, `Scale = 1.0` | **33.2 FPS avg** (`~30.1 ms`) | Lossless (`PSNR = 30.49 dB`), `0` skipped render passes |
| **True Native 1440p (Dense City Traffic)** | `Series X`, `2560x1440`, `Scale = 1.0` (`6,430` draws/f) | **31.83 FPS avg** (`p50 = 31.14 ms`, `p99 = 45.15–50.99 ms`) | `9,701 MB` active VRAM, `0` shader misses, `0` crashes |
| **True Native 1440p (Heavy Urban / Interiors)** | `Series X`, `2560x1440`, `Scale = 1.0` (`7,600–8,200` draws/f) | **25–30 FPS native** | Full lighting, reflections, hair, DOF & weathering |
| **Native 1440p + FrameGen (2X / 4X)** | `Series X`, `2560x1440`, `Scale = 1.0` + MFG | **62–120+ FPS displayed** | Live in-game toggle via `F1` menu |
| **DLSS Quality / FSR 3.1 Quality + FG** | `Series X`, `2560x1440` output | **70–130+ FPS displayed** | NVIDIA Streamline `2.14.16` / AMD FidelityFX DX12 |

*(Progression note: early `Series X` `2560x1440` `Scale = 1.0` baseline prior to Waves P1–P13 ran at `4.7–5.3 FPS` / `190–211 ms` on the identical test rig — a **>6.3x** native lossless speedup.)*

---

## Architecture & Engineering Highlights (Waves P1–P13, Translator v30)

1. **RDNA2-to-DXIL Shader Compiler (`crates/victory-shader`, `TRANSLATOR_VERSION = 30`):**
   - Modular SSA lowering (`valu16`, `analysis`, `pack`, `isa_fixes`, `quad`) with source-hash `translation_fingerprint()` (`build.rs` excludes `*_tests.rs`).
   - Dead-guard VGPR `select` elision, Wave64 half-LDS barrier batching, live interpolant pruning, `KIND_NATIVE_UNPACKED`, per-element `PSV0` masks, `VICTORY_QUAD_BALLOT_GUARD`, `VICTORY_GROUP_PACK`, and default `VICTORY_SHADOW_RAYS_LIT=1`.
   - Native `VICTORY_HOST_FLOAT` fast-math lowering on NVIDIA with bit-exact RTX 50-series Blackwell `legacy_mul(x, ±1.0)` `±0.0`/subnormal FTZ preservation (`434/434` shader hardware tests + `25/25` hot game shaders `dxil.dll`-validated).
2. **D3D12 Backend, Descriptor Remapping & Residency (`crates/victory-gpu`):**
   - **NVIDIA 1M Descriptor Heap Bypass (`SLOT_REMAP` `t251` + 3 Heap Banks + `VICTORY_SLOT_EVICT=1`):** `0` descriptor cap errors across `44M+` slot writes, `PORTABLE_DYNAMIC_DEFAULT = 393,216`, `VICTORY_DUE_INDEX=1`, and `VICTORY_PORT_CBV=0` full-color preservation.
   - **Targeted D3D12 Enhanced Barriers (`VICTORY_NATIVE_BARRIERS=targeted`) & Multi-Core Ports (`6`, `7`, `RT`):** Per-list UAV/budget dirty tracking, `BatchScratchPool` (`VICTORY_BATCH_SCRATCH_POOL=1`), `SharedDeadline` + `4,096`-way sharded pipeline loading locks, `VICTORY_ROOT_CACHE=1`, `VICTORY_WAIT_SHARE=1`, and lock-free placed-block remap filtering (`-38.4%` port 6 fault wait).
   - **Hardware-Adaptive VRAM Tiering:** `launch-victory.ps1` queries 64-bit `HardwareInformation.qwMemorySize` from the Windows registry (avoiding `Win32_VideoController` 4 GiB `uint32` overflow):
     - **12 GB+ GPUs:** Keeps small-texture pooling (`VICTORY_POOL_SMALL=1`, `VICTORY_TEX_PARK=0`) in fast local VRAM (`+2.13 FPS`, `-10 ms` `p99`).
     - **8–10 GB GPUs:** Automatically enables `VICTORY_TEX_PARK=1` to park cold overflow textures in L0 system RAM and prevent VRAM exhaustion.
   - **Daytime Shadow & Streaming Stability:** Shared-grid canopy AO (`VICTORY_AMBIENT_ONCE=1`, `VICTORY_AMBIENT_CHROMA_SCRUB=1`, `VICTORY_AMBIENT_AIR=0.8`, `VICTORY_AMBIENT_MARCH=0.6`), `Shadow::by_address` 4 GiB window leak fix, and smooth texture catch-up (`VICTORY_TEXTURE_STAGE_MS=24`, `VICTORY_TEXTURE_CATCHUP=1`, `VICTORY_TEXSPK_PASS_MS=12`).
3. **Xbox System HLE & Formats (`crates/victory-hle`, `crates/victory-formats`):**
   - `XMemFreeDefault` (`ALLOC_32BIT`) range-scoped `title_memory_remapping_of` lock + `MEM_COALESCE_PLACEHOLDERS` fallback in `show()` + `VICTORY_REMAP_SAME=1` no-op page remap skip + `GetWriteWatch` split by `AllocationBase` (`234/234` HLE tests pass).
   - BC7 mode `4 | 5` channel rotation fix & mode-specialized `bc7_block` decoder + static `LAYOUTS` XMA table (`50/50` format tests pass).

---

## Building from Source

### Prerequisites
- Windows 10/11 x64, Rust toolchain (see `rust-toolchain.toml`), MSVC Build Tools.

### Build & Policy Check
```powershell
cargo run --release -p xtask -- policy
cargo build --release -p victory
.\scripts\get-agility-sdk.ps1
```

### Run Against Your Title Dump
```powershell
.\Play-GTA6-1440p-Native.bat -TitleExe "D:\Games\GTA6\game_scarlett_master_nowd.exe"
```

---

## In-Game Controls & Overlays

- **`F1`** — Live Emulator Menu (switch Native / DLSS / FSR 3.1, Upscale Mode, DLSS Preset, and Live 2X–6X Frame Generation)
- **`F2` or Middle Mouse Button** — Lock / unlock mouse cursor for smooth analog camera look
- **`Esc`** — Release mouse cursor
- **`F7` / `F8`** — Decrease / increase mouse sensitivity
- **`F6`** — Cycle alternative PC control layout
- **`F3`** — Toggle real-time frame-time / draw-call / VRAM telemetry panel

---

## License & Credits

Licensed under **GPL-3.0-or-later** ([LICENSE](LICENSE)). Full upstream and cross-fork engineering attribution is maintained in [CREDITS.md](CREDITS.md).
