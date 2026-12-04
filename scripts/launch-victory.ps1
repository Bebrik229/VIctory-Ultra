<#
.SYNOPSIS
    VIctory-Ultra (P13 Release | Translator v30) - Portable & Source-Tree Hardware-Adaptive Launcher.
.DESCRIPTION
    Supports both standalone portable release bundles and source-repository builds (`target\release\victory.exe`).
    Automatically detects discrete GPU vendor (NVIDIA / AMD / Intel) and 64-bit dedicated VRAM tier
    (12GB+ fast local VRAM vs 8-10GB L0 texture parking), applies Waves P1-P13 lossless settings,
    wires the live F1 in-game menu (Native / DLSS / FSR 3.1 / Multi-Frame Generation), and supports
    offline PSO warming (`-WarmOnly`) with 100% identical shader translation fingerprint.
#>
param(
    [string]$TitleExe = '',
    [string]$CacheDir = '',
    [string]$DataDir = '',
    [string]$LogDir = '',
    [string]$ExeOverride = '',
    [ValidateSet('series-s', 'series-x')]
    [string]$Console = 'series-x',
    [ValidateSet('1280x720', '1664x936', '1920x1080', '2560x1440', '3840x2160')]
    [string]$Output = '2560x1440',
    [double]$Scale = 1.0,
    [ValidateSet('native', 'off', 'dlss', 'fsr')]
    [string]$Upscaler = 'native',
    [ValidateSet('quality', 'balanced', 'performance', 'ultraperformance', 'ultra-performance', 'dlaa')]
    [string]$UpscaleMode = 'quality',
    [ValidateSet('', 'default', 'j', 'k', 'l', 'm')]
    [string]$DlssPreset = '',
    [ValidateRange(0, 6)]
    [int]$FrameGen = 0,
    [ValidateSet('auto', 'dlss', 'fsr')]
    [string]$FgType = 'auto',
    [string]$StreamlineDir = '',
    [string]$FidelityFxDir = '',
    [switch]$Quality,
    [switch]$SmoothMotion,
    [switch]$WarmOnly,
    [switch]$WarmAll,
    [switch]$IgnoreMenuSettings,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'

$BundleRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$IsSourceRepo = Test-Path -LiteralPath (Join-Path $BundleRoot '.victory-root')

# 1. Resolve victory.exe (standalone bundle root -> target\release -> CARGO_TARGET_DIR\release)
$ExePath = $null
if ($ExeOverride) {
    $ExePath = $ExeOverride
} else {
    $exeCandidates = @(
        (Join-Path $BundleRoot 'victory.exe'),
        (Join-Path $BundleRoot 'target\release\victory.exe')
    )
    if ($env:CARGO_TARGET_DIR) {
        $exeCandidates += (Join-Path $env:CARGO_TARGET_DIR 'release\victory.exe')
    }
    $ExePath = $exeCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
}
if (-not $ExePath -or -not (Test-Path -LiteralPath $ExePath)) {
    throw "Missing victory.exe under $BundleRoot. Download the prebuilt release zip or build with: cargo build --release -p victory"
}
$ExePath = (Resolve-Path -LiteralPath $ExePath).Path
$ExeDir = Split-Path -Parent $ExePath

# 2. Verify or auto-fetch Agility SDK 1.619.6 (prevents D3D12_ERROR_INVALID_REDIST 0x887E0003)
$AgilityDir = Join-Path $ExeDir 'D3D12'
$AgilityCore = Join-Path $AgilityDir 'D3D12Core.dll'
if (-not (Test-Path -LiteralPath $AgilityCore)) {
    $getAgility = Join-Path $BundleRoot 'scripts\get-agility-sdk.ps1'
    if (Test-Path -LiteralPath $getAgility) {
        Write-Host "[VIctory] Fetching DirectX 12 Agility SDK 1.619.6 into $AgilityDir..." -ForegroundColor Yellow
        & $getAgility -OutDir $AgilityDir
    }
}
if (-not (Test-Path -LiteralPath $AgilityCore)) {
    throw "Missing D3D12\D3D12Core.dll next to victory.exe ($AgilityCore)."
}

# 3. Resolve storage directories (portable inside standalone bundle; outside repo when .victory-root exists)
$DefaultStorageRoot = if ($IsSourceRepo) { Join-Path $env:LOCALAPPDATA 'VIctory-Ultra' } else { $BundleRoot }
if (-not $CacheDir) {
    $CacheDir = if ($env:VICTORY_CACHE_DIR) { $env:VICTORY_CACHE_DIR } else { Join-Path $DefaultStorageRoot 'shader-cache' }
}
if (-not $DataDir) {
    $DataDir = if ($env:VICTORY_DATA_DIR) { $env:VICTORY_DATA_DIR } else { Join-Path $DefaultStorageRoot 'user-saves' }
}
if (-not $LogDir) {
    $LogDir = Join-Path $DefaultStorageRoot 'logs'
}
$SettingsDir = Join-Path $DefaultStorageRoot 'settings'
foreach ($dir in @($CacheDir, $DataDir, $LogDir, $SettingsDir, (Join-Path $CacheDir 'pipelines'))) {
    if (-not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
}
$CacheDir = (Resolve-Path -LiteralPath $CacheDir).Path
$DataDir = (Resolve-Path -LiteralPath $DataDir).Path
$LogDir = (Resolve-Path -LiteralPath $LogDir).Path

foreach ($seedName in @('early-pipelines.txt', 'static-samplers.txt')) {
    $bundleSeed = Join-Path $BundleRoot "shader-cache\pipelines\$seedName"
    $targetSeed = Join-Path $CacheDir "pipelines\$seedName"
    if ((Test-Path -LiteralPath $bundleSeed) -and -not (Test-Path -LiteralPath $targetSeed)) {
        Copy-Item -LiteralPath $bundleSeed -Destination $targetSeed -Force
    }
}

# 4. Auto-discover title executable (game_scarlett_master_nowd.exe preferred over game_scarlett_master.exe)
function Find-TitleExecutable {
    param([string]$ExplicitExe)
    $exeNames = @('game_scarlett_master_nowd.exe', 'game_scarlett_master.exe')

    if ($ExplicitExe) {
        if (Test-Path -LiteralPath $ExplicitExe -PathType Leaf) {
            return (Resolve-Path -LiteralPath $ExplicitExe).Path
        }
        if (Test-Path -LiteralPath $ExplicitExe -PathType Container) {
            foreach ($n in $exeNames) {
                $p = Join-Path $ExplicitExe $n
                if (Test-Path -LiteralPath $p -PathType Leaf) { return (Resolve-Path -LiteralPath $p).Path }
            }
        }
    }

    if ($env:VICTORY_TITLE_EXE -and (Test-Path -LiteralPath $env:VICTORY_TITLE_EXE -PathType Leaf)) {
        return (Resolve-Path -LiteralPath $env:VICTORY_TITLE_EXE).Path
    }

    $searchDirs = [System.Collections.Generic.List[string]]::new()
    $gamePathTxt = Join-Path $DefaultStorageRoot 'game_path.txt'
    $bundleGamePathTxt = Join-Path $BundleRoot 'game_path.txt'
    foreach ($gp in @($bundleGamePathTxt, $gamePathTxt)) {
        if (Test-Path -LiteralPath $gp -PathType Leaf) {
            foreach ($line in Get-Content -LiteralPath $gp) {
                $trimmed = $line.Trim().Trim('"').Trim("'")
                if (-not $trimmed -or $trimmed.StartsWith('#')) { continue }
                if (Test-Path -LiteralPath $trimmed -PathType Leaf) {
                    return (Resolve-Path -LiteralPath $trimmed).Path
                }
                if (Test-Path -LiteralPath $trimmed -PathType Container) {
                    $searchDirs.Add($trimmed)
                }
            }
        }
    }

    if ($env:VICTORY_GAME_DIR -and (Test-Path -LiteralPath $env:VICTORY_GAME_DIR -PathType Container)) {
        $searchDirs.Add($env:VICTORY_GAME_DIR)
    }

    $localToml = Join-Path $BundleRoot 'victory.toml'
    if (Test-Path -LiteralPath $localToml -PathType Leaf) {
        foreach ($line in Get-Content -LiteralPath $localToml) {
            if ($line -match "^\s*game_dir\s*=\s*['""]([^'""]+)['""]") {
                if (Test-Path -LiteralPath $Matches[1] -PathType Container) {
                    $searchDirs.Add($Matches[1])
                }
            }
        }
    }

    if (-not $IsSourceRepo) {
        $searchDirs.Add($BundleRoot)
    }
    $parentDir = Split-Path -Parent $BundleRoot
    if ($parentDir -and (Test-Path -LiteralPath $parentDir -PathType Container)) {
        $searchDirs.Add($parentDir)
        Get-ChildItem -LiteralPath $parentDir -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match 'GTA|scarlett|Americas|CYBERLEEK' } |
            ForEach-Object { $searchDirs.Add($_.FullName) }
    }

    foreach ($d in $searchDirs) {
        foreach ($n in $exeNames) {
            $candidate = Join-Path $d $n
            if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                return (Resolve-Path -LiteralPath $candidate).Path
            }
        }
    }

    if (-not $DryRun -and -not $WarmOnly -and [Environment]::UserInteractive) {
        try {
            Add-Type -AssemblyName System.Windows.Forms -ErrorAction Stop
            $dlg = New-Object System.Windows.Forms.OpenFileDialog
            $dlg.Title = 'VIctory: Select game_scarlett_master_nowd.exe or game_scarlett_master.exe'
            $dlg.Filter = 'Xbox Title Executable (game_scarlett_master*.exe)|game_scarlett_master*.exe|Executable (*.exe)|*.exe'
            if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK -and (Test-Path -LiteralPath $dlg.FileName)) {
                $saveTarget = if ($IsSourceRepo) { $gamePathTxt } else { $bundleGamePathTxt }
                Set-Content -LiteralPath $saveTarget -Value $dlg.FileName -Encoding UTF8
                return (Resolve-Path -LiteralPath $dlg.FileName).Path
            }
        } catch {}
    }

    return $null
}

$ResolvedTitleExe = Find-TitleExecutable -ExplicitExe $TitleExe
if (-not $WarmOnly -and -not $ResolvedTitleExe) {
    throw "Could not find game_scarlett_master_nowd.exe or game_scarlett_master.exe. Pass -TitleExe <path>, set VICTORY_GAME_DIR, or place VIctory-Emulator beside/inside your game folder."
}

# 5. Detect Discrete GPU Vendor & 64-bit Dedicated VRAM (avoids Win32_VideoController 4GB uint32 wrap)
function Get-PrimaryGpuInfo {
    $gpus = @()
    $regClass = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
    Get-ChildItem -Path $regClass -ErrorAction SilentlyContinue |
        Where-Object { $_.PSChildName -match '^\d{4}$' } |
        ForEach-Object {
            $p = Get-ItemProperty -LiteralPath $_.PSPath -ErrorAction SilentlyContinue
            $desc = [string]$p.'DriverDesc'
            if (-not $desc) { return }
            if ($desc -match 'Virtual|Basic Render|Parsec|MuMu|Remote|Indirect|LuminonCore') { return }
            $qw = $p.'HardwareInformation.qwMemorySize'
            $bytes = 0L
            if ($qw -is [byte[]] -and $qw.Length -ge 8) {
                $bytes = [BitConverter]::ToInt64($qw, 0)
            } elseif ($null -ne $qw) {
                try { $bytes = [int64]$qw } catch { $bytes = 0L }
            }
            $gpus += [pscustomobject]@{
                Name   = $desc.Trim()
                VramMB = [int][Math]::Round($bytes / 1MB, 0)
            }
        }
    if ($gpus.Count -eq 0) {
        return [pscustomobject]@{ Name = 'Unknown GPU'; VramMB = 0; Vendor = 'Unknown' }
    }
    $best = $gpus | Sort-Object VramMB -Descending | Select-Object -First 1
    $vendor = if ($best.Name -match 'NVIDIA|GeForce|RTX|GTX|Quadro') {
        'NVIDIA'
    } elseif ($best.Name -match 'AMD|Radeon') {
        'AMD'
    } elseif ($best.Name -match 'Intel|Arc') {
        'Intel'
    } else {
        'Other'
    }
    return [pscustomobject]@{
        Name   = $best.Name
        VramMB = $best.VramMB
        Vendor = $vendor
    }
}

$Gpu = Get-PrimaryGpuInfo
$LogicalCores = [Math]::Max(4, [Environment]::ProcessorCount)
$HasWarmLibrary = (Get-ChildItem -Path (Join-Path $CacheDir 'pipelines') -Filter 'host-pipelines*.bin' -File -ErrorAction SilentlyContinue | Measure-Object).Count -gt 0

# 6. Apply Verified Waves P1-P13 Lossless Runtime Configuration
$env:VICTORY_CONFIG = ''
$env:VICTORY_CACHE_DIR = $CacheDir
$env:VICTORY_DATA_DIR = $DataDir
if ($ResolvedTitleExe) {
    $env:VICTORY_GAME_DIR = Split-Path -Parent $ResolvedTitleExe
}

$env:VICTORY_LOG = if ($env:VICTORY_LOG) { $env:VICTORY_LOG } else { 'info' }
$env:XCL_NETWORK = '0'

if (-not $env:VICTORY_D3D12_ADAPTER) {
    if ($Gpu.Vendor -eq 'NVIDIA') {
        $env:VICTORY_D3D12_ADAPTER = 'NVIDIA'
    } elseif ($Gpu.VramMB -ge 2048 -and $Gpu.Name -ne 'Unknown GPU') {
        $env:VICTORY_D3D12_ADAPTER = $Gpu.Name
    }
}

$vramTierLabel = '12GB+ Fast Local VRAM'
$is8GbTier = $false
if ($Gpu.VramMB -gt 0 -and $Gpu.VramMB -lt 9500) {
    $is8GbTier = $true
    if (-not $env:VICTORY_POOL_SMALL) { $env:VICTORY_POOL_SMALL = '1' }
    if (-not $env:VICTORY_TEX_PARK) { $env:VICTORY_TEX_PARK = '1' }
    if (-not $env:VICTORY_TEXTURE_ROOM_PERCENT) { $env:VICTORY_TEXTURE_ROOM_PERCENT = '62' }
    if (-not $env:VICTORY_TEX_PARK_PERCENT) { $env:VICTORY_TEX_PARK_PERCENT = '62' }
    if (-not $env:VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS) { $env:VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS = '0' }
    if (-not $env:VICTORY_CARD_BUFFERS_MB) { $env:VICTORY_CARD_BUFFERS_MB = '768' }
    if (-not $env:VICTORY_CARD_BUFFERS_MIN_MB) { $env:VICTORY_CARD_BUFFERS_MIN_MB = '1' }
    if (-not $env:VICTORY_SPARE_BLOCKS) { $env:VICTORY_SPARE_BLOCKS = '1' }
    if (-not $env:VICTORY_KEEP_FREED) { $env:VICTORY_KEEP_FREED = '0' }
    $vramTierLabel = '8GB Safe Series-X Tier (TEX_PARK=1, Room=68%, Buf>=1MB/768MB)'
} elseif ($Gpu.VramMB -ge 9500 -and $Gpu.VramMB -lt 11000) {
    if (-not $env:VICTORY_POOL_SMALL) { $env:VICTORY_POOL_SMALL = '1' }
    if (-not $env:VICTORY_TEX_PARK) { $env:VICTORY_TEX_PARK = '1' }
    if (-not $env:VICTORY_TEXTURE_ROOM_PERCENT) { $env:VICTORY_TEXTURE_ROOM_PERCENT = '74' }
    if (-not $env:VICTORY_TEX_PARK_PERCENT) { $env:VICTORY_TEX_PARK_PERCENT = '74' }
    if (-not $env:VICTORY_CARD_BUFFERS_MB) { $env:VICTORY_CARD_BUFFERS_MB = '512' }
    if (-not $env:VICTORY_SPARE_BLOCKS) { $env:VICTORY_SPARE_BLOCKS = '2' }
    $vramTierLabel = '10GB Safe Texture Parking (TEX_PARK=1, Room=74%)'
} else {
    if (-not $env:VICTORY_POOL_SMALL) { $env:VICTORY_POOL_SMALL = '1' }
    if (-not $env:VICTORY_TEX_PARK) { $env:VICTORY_TEX_PARK = '0' }
    if (-not $env:VICTORY_CARD_BUFFERS_MB) { $env:VICTORY_CARD_BUFFERS_MB = '1024' }
}

$env:VICTORY_OUTPUT = $Output
$env:VICTORY_FRAME_INTERVAL_MS = if ($env:VICTORY_FRAME_INTERVAL_MS) { $env:VICTORY_FRAME_INTERVAL_MS } else { '0' }
$env:VICTORY_PANEL = if ($env:VICTORY_PANEL) { $env:VICTORY_PANEL } else { '0' }
$env:VICTORY_PC_CONTROLS = if ($env:VICTORY_PC_CONTROLS) { $env:VICTORY_PC_CONTROLS } else { '1' }
$env:VICTORY_MOUSE_LOOK = if ($env:VICTORY_MOUSE_LOOK) { $env:VICTORY_MOUSE_LOOK } else { '1' }
$env:VICTORY_MOUSE_SENS = if ($env:VICTORY_MOUSE_SENS) { $env:VICTORY_MOUSE_SENS } else { '1.0' }
$env:VICTORY_MOUSE_INVERT_Y = if ($env:VICTORY_MOUSE_INVERT_Y) { $env:VICTORY_MOUSE_INVERT_Y } else { '0' }

$env:VICTORY_SLOT_REMAP = '1'
$env:VICTORY_FAST_WAVE_BASE = if ($env:VICTORY_FAST_WAVE_BASE) { $env:VICTORY_FAST_WAVE_BASE } else { '0' }
$env:VICTORY_HEAP_BANKS = '3'
$env:VICTORY_BVH_MISS = '1'
$env:VICTORY_BVH_NO_HIT = if ($env:VICTORY_BVH_NO_HIT) { $env:VICTORY_BVH_NO_HIT } else { '1' }
$env:VICTORY_PROBE_RAYS = if ($env:VICTORY_PROBE_RAYS) { $env:VICTORY_PROBE_RAYS } else { '1' }
$env:VICTORY_SHADOW_RAYS_LIT = if ($env:VICTORY_SHADOW_RAYS_LIT) { $env:VICTORY_SHADOW_RAYS_LIT } else { '1' }
$env:VICTORY_NAN_SCRUB = if ($env:VICTORY_NAN_SCRUB) { $env:VICTORY_NAN_SCRUB } else { '1' }

$env:VICTORY_AMBIENT = if ($env:VICTORY_AMBIENT) { $env:VICTORY_AMBIENT } else { '0.8' }
$env:VICTORY_AMBIENT_ONCE = if ($env:VICTORY_AMBIENT_ONCE) { $env:VICTORY_AMBIENT_ONCE } else { '1' }
$env:VICTORY_AMBIENT_AIR = if ($env:VICTORY_AMBIENT_AIR) { $env:VICTORY_AMBIENT_AIR } else { '0.8' }
$env:VICTORY_AMBIENT_REFLECT = if ($env:VICTORY_AMBIENT_REFLECT) { $env:VICTORY_AMBIENT_REFLECT } else { '1.0' }
$env:VICTORY_AMBIENT_MOST = '2'
$env:VICTORY_AMBIENT_MARCH = if ($env:VICTORY_AMBIENT_MARCH) { $env:VICTORY_AMBIENT_MARCH } else { '0.6' }
$env:VICTORY_AMBIENT_CHROMA_SCRUB = if ($env:VICTORY_AMBIENT_CHROMA_SCRUB) { $env:VICTORY_AMBIENT_CHROMA_SCRUB } else { '1' }
$env:VICTORY_HAIR = if ($env:VICTORY_HAIR) { $env:VICTORY_HAIR } else { '1' }
$env:VICTORY_WATER_LIGHT = if ($env:VICTORY_WATER_LIGHT) { $env:VICTORY_WATER_LIGHT } else { '1' }
$env:VICTORY_WET_WEATHERING = if ($env:VICTORY_WET_WEATHERING) { $env:VICTORY_WET_WEATHERING } else { '1' }
$env:VICTORY_SKIN_WEATHERING = if ($env:VICTORY_SKIN_WEATHERING) { $env:VICTORY_SKIN_WEATHERING } else { '1' }
$env:VICTORY_DOF = if ($env:VICTORY_DOF) { $env:VICTORY_DOF } else { '1' }
$env:VICTORY_ACTIVATE_RAYS = if ($env:VICTORY_ACTIVATE_RAYS) { $env:VICTORY_ACTIVATE_RAYS } else { '1' }
$env:VICTORY_MOTION_BLUR_OFF = if ($env:VICTORY_MOTION_BLUR_OFF) { $env:VICTORY_MOTION_BLUR_OFF } else { '0' }

$env:VICTORY_SLOT_EVICT = if ($env:VICTORY_SLOT_EVICT) { $env:VICTORY_SLOT_EVICT } else { '1' }
$env:VICTORY_RIPE_BLOCKS = if ($env:VICTORY_RIPE_BLOCKS) { $env:VICTORY_RIPE_BLOCKS } else { '2' }
$env:VICTORY_TEXTURE_STAGE_MS = if ($env:VICTORY_TEXTURE_STAGE_MS) { $env:VICTORY_TEXTURE_STAGE_MS } else { '24' }
$env:VICTORY_TEXTURE_CATCHUP = if ($env:VICTORY_TEXTURE_CATCHUP) { $env:VICTORY_TEXTURE_CATCHUP } else { '1' }
$env:VICTORY_TEXSPK_PASS_MS = if ($env:VICTORY_TEXSPK_PASS_MS) { $env:VICTORY_TEXSPK_PASS_MS } else { '12' }
$env:VICTORY_BAKE_TEXTURES_MS = if ($env:VICTORY_BAKE_TEXTURES_MS) { $env:VICTORY_BAKE_TEXTURES_MS } else { '10000' }

$defaultPipeWorkers = if ($HasWarmLibrary) { 4 } else { [Math]::Min(12, [Math]::Max(4, [int][Math]::Floor($LogicalCores * 0.66))) }
$defaultThinThreads = if ($LogicalCores -ge 12) { 7 } elseif ($LogicalCores -ge 8) { 6 } else { 4 }
$defaultWideThreads = if ($LogicalCores -ge 12) { 8 } else { [Math]::Max(4, $LogicalCores - 2) }

$env:VICTORY_SKIP_PIPELINES = if ($env:VICTORY_SKIP_PIPELINES) { $env:VICTORY_SKIP_PIPELINES } else { 'none' }
$env:VICTORY_PIPELINE_WAIT_MS = '25'
$env:VICTORY_PIPELINE_WORKERS = if ($env:VICTORY_PIPELINE_WORKERS) { $env:VICTORY_PIPELINE_WORKERS } else { "$defaultPipeWorkers" }
$env:VICTORY_PIPELINE_BOOK = if ($env:VICTORY_PIPELINE_BOOK) { $env:VICTORY_PIPELINE_BOOK } else { '1' }
$env:VICTORY_PLACED_ORDER = '1'
$env:VICTORY_NATIVE_BARRIERS = if ($env:VICTORY_NATIVE_BARRIERS) { $env:VICTORY_NATIVE_BARRIERS } else { 'targeted' }

$env:VICTORY_PORT_RT = if ($env:VICTORY_PORT_RT) { $env:VICTORY_PORT_RT } else { '1' }
$env:VICTORY_REAPER = if ($env:VICTORY_REAPER) { $env:VICTORY_REAPER } else { '1' }
$env:VICTORY_REAPER_THREADS = if ($env:VICTORY_REAPER_THREADS) { $env:VICTORY_REAPER_THREADS } else { '4' }
$env:VICTORY_COPY_AHEAD = if ($env:VICTORY_COPY_AHEAD) { $env:VICTORY_COPY_AHEAD } else { '0' }
$env:VICTORY_PRELUDE_POOL = if ($env:VICTORY_PRELUDE_POOL) { $env:VICTORY_PRELUDE_POOL } else { '1' }
$env:VICTORY_SECTION_MB = if ($env:VICTORY_SECTION_MB) { $env:VICTORY_SECTION_MB } else { '2' }
$env:VICTORY_THIN_THREADS = if ($env:VICTORY_THIN_THREADS) { $env:VICTORY_THIN_THREADS } else { "$defaultThinThreads" }
$env:VICTORY_WIDE_THREADS = if ($env:VICTORY_WIDE_THREADS) { $env:VICTORY_WIDE_THREADS } else { "$defaultWideThreads" }
$env:VICTORY_VIEW_THREADS = if ($env:VICTORY_VIEW_THREADS) { $env:VICTORY_VIEW_THREADS } else { "$defaultWideThreads" }
$env:VICTORY_LANE_CORE = if ($env:VICTORY_LANE_CORE) { $env:VICTORY_LANE_CORE } else { '0' }
$env:VICTORY_RT_SKIP_DEAD = if ($env:VICTORY_RT_SKIP_DEAD) { $env:VICTORY_RT_SKIP_DEAD } else { '0' }
$env:VICTORY_SAMPLERS_MADE = if ($env:VICTORY_SAMPLERS_MADE) { $env:VICTORY_SAMPLERS_MADE } else { '0' }
$env:VICTORY_LIBRARY_STATIC_SAMPLERS = if ($env:VICTORY_LIBRARY_STATIC_SAMPLERS) { $env:VICTORY_LIBRARY_STATIC_SAMPLERS } else { '1' }
$env:VICTORY_D3D12_BACKGROUND_LOW = if ($env:VICTORY_D3D12_BACKGROUND_LOW) { $env:VICTORY_D3D12_BACKGROUND_LOW } else { '1' }

$env:VICTORY_TABLE_MEMO = if ($env:VICTORY_TABLE_MEMO) { $env:VICTORY_TABLE_MEMO } else { '1' }
$env:VICTORY_TABLE_MEMO_SLOTS = if ($env:VICTORY_TABLE_MEMO_SLOTS) { $env:VICTORY_TABLE_MEMO_SLOTS } else { '1' }
$env:VICTORY_TABLE_NAMED_ONLY = if ($env:VICTORY_TABLE_NAMED_ONLY) { $env:VICTORY_TABLE_NAMED_ONLY } else { '1' }
$env:VICTORY_LIST_HOLD = if ($env:VICTORY_LIST_HOLD) { $env:VICTORY_LIST_HOLD } else { '1' }
$env:VICTORY_QUEUE_MARKS = if ($env:VICTORY_QUEUE_MARKS) { $env:VICTORY_QUEUE_MARKS } else { '1' }
$env:VICTORY_LIST_ALIAS_EXACT = if ($env:VICTORY_LIST_ALIAS_EXACT) { $env:VICTORY_LIST_ALIAS_EXACT } else { '1' }
$env:VICTORY_BIND_FILTER = if ($env:VICTORY_BIND_FILTER) { $env:VICTORY_BIND_FILTER } else { '1' }
$env:VICTORY_BIND_SAME = if ($env:VICTORY_BIND_SAME) { $env:VICTORY_BIND_SAME } else { '0' }
$env:VICTORY_HEAP_SYNC = if ($env:VICTORY_HEAP_SYNC) { $env:VICTORY_HEAP_SYNC } else { '1' }
$env:VICTORY_HEAP_RECHECK = if ($env:VICTORY_HEAP_RECHECK) { $env:VICTORY_HEAP_RECHECK } else { '0' }
$env:VICTORY_CLEAN_STAMP = if ($env:VICTORY_CLEAN_STAMP) { $env:VICTORY_CLEAN_STAMP } else { '0' }
$env:VICTORY_SKIP_UNUSED_STAMPS = if ($env:VICTORY_SKIP_UNUSED_STAMPS) { $env:VICTORY_SKIP_UNUSED_STAMPS } else { '1' }
$env:VICTORY_ASK_SPREAD = if ($env:VICTORY_ASK_SPREAD) { $env:VICTORY_ASK_SPREAD } else { '0' }
$env:VICTORY_GUARD_REST = if ($env:VICTORY_GUARD_REST) { $env:VICTORY_GUARD_REST } else { '1' }
$env:VICTORY_E5_ALPHA_ONE = if ($env:VICTORY_E5_ALPHA_ONE) { $env:VICTORY_E5_ALPHA_ONE } else { '1' }
$env:VICTORY_CAST_E5 = if ($env:VICTORY_CAST_E5) { $env:VICTORY_CAST_E5 } else { '0' }
$env:VICTORY_ACTIVE_CARD_WINDOWS = if ($env:VICTORY_ACTIVE_CARD_WINDOWS) { $env:VICTORY_ACTIVE_CARD_WINDOWS } else { '1' }
$env:VICTORY_BAKE_DELTA = if ($env:VICTORY_BAKE_DELTA) { $env:VICTORY_BAKE_DELTA } else { '1' }
$env:VICTORY_PREPARE_WIDE = if ($env:VICTORY_PREPARE_WIDE) { $env:VICTORY_PREPARE_WIDE } else { '1' }
$env:VICTORY_UNDER_FUSED = if ($env:VICTORY_UNDER_FUSED) { $env:VICTORY_UNDER_FUSED } else { '1' }
$env:VICTORY_REFRESH_ONCE = if ($env:VICTORY_REFRESH_ONCE) { $env:VICTORY_REFRESH_ONCE } else { '1' }
$env:VICTORY_NARROW_WRITES = if ($env:VICTORY_NARROW_WRITES) { $env:VICTORY_NARROW_WRITES } else { '1' }
$env:VICTORY_FILL_FROM_PLACED = if ($env:VICTORY_FILL_FROM_PLACED) { $env:VICTORY_FILL_FROM_PLACED } else { '1' }
$env:VICTORY_ASK_KEPT_EARLY = if ($env:VICTORY_ASK_KEPT_EARLY) { $env:VICTORY_ASK_KEPT_EARLY } else { '1' }
$env:VICTORY_ASK_ONCE_GUARDS = if ($env:VICTORY_ASK_ONCE_GUARDS) { $env:VICTORY_ASK_ONCE_GUARDS } else { '1' }
$env:VICTORY_CARD_LISTS = if ($env:VICTORY_CARD_LISTS) { $env:VICTORY_CARD_LISTS } else { '1' }
$env:VICTORY_WIDE_MERGE = if ($env:VICTORY_WIDE_MERGE) { $env:VICTORY_WIDE_MERGE } else { '1' }
$env:VICTORY_ASK_FIRST = if ($env:VICTORY_ASK_FIRST) { $env:VICTORY_ASK_FIRST } else { '1' }
$env:VICTORY_PARALLEL_PRELUDES = if ($env:VICTORY_PARALLEL_PRELUDES) { $env:VICTORY_PARALLEL_PRELUDES } else { '1' }
$env:VICTORY_WAIT_SPIN = if ($env:VICTORY_WAIT_SPIN) { $env:VICTORY_WAIT_SPIN } else { '100' }
$env:VICTORY_FILL_TITLE = if ($env:VICTORY_FILL_TITLE) { $env:VICTORY_FILL_TITLE } else { '0' }
$env:VICTORY_HEAP_ROUND = if ($env:VICTORY_HEAP_ROUND) { $env:VICTORY_HEAP_ROUND } else { '0' }
$env:VICTORY_HEAP_RESCAN_FRAMES = if ($env:VICTORY_HEAP_RESCAN_FRAMES) { $env:VICTORY_HEAP_RESCAN_FRAMES } else { '0' }
$env:VICTORY_LATE_WAIT_LISTS = if ($env:VICTORY_LATE_WAIT_LISTS) { $env:VICTORY_LATE_WAIT_LISTS } else { '1024' }

$env:VICTORY_LEVELS_ON_DEMAND = if ($env:VICTORY_LEVELS_ON_DEMAND) { $env:VICTORY_LEVELS_ON_DEMAND } else { '0' }
if ($is8GbTier) {
    Remove-Item Env:VICTORY_CARD_BUFFERS_MIN_KB -ErrorAction SilentlyContinue
} else {
    $env:VICTORY_CARD_BUFFERS_MIN_KB = if ($env:VICTORY_CARD_BUFFERS_MIN_KB) { $env:VICTORY_CARD_BUFFERS_MIN_KB } else { '64' }
}
$env:VICTORY_CARD_BUFFERS_MIN_MB = if ($env:VICTORY_CARD_BUFFERS_MIN_MB) { $env:VICTORY_CARD_BUFFERS_MIN_MB } else { '1' }
$env:VICTORY_SPARE_BLOCKS = if ($env:VICTORY_SPARE_BLOCKS) { $env:VICTORY_SPARE_BLOCKS } else { '4' }
$env:VICTORY_WC_NO_BACK = if ($env:VICTORY_WC_NO_BACK) { $env:VICTORY_WC_NO_BACK } else { '1' }
$env:VICTORY_WC_NO_BACK_MIN_KB = if ($env:VICTORY_WC_NO_BACK_MIN_KB) { $env:VICTORY_WC_NO_BACK_MIN_KB } else { '1024' }
$env:VICTORY_WATCH_XMEM_ALLOC = if ($env:VICTORY_WATCH_XMEM_ALLOC) { $env:VICTORY_WATCH_XMEM_ALLOC } else { '1' }
$env:VICTORY_SWEEP_PRESS_BY_ROOM = if ($env:VICTORY_SWEEP_PRESS_BY_ROOM) { $env:VICTORY_SWEEP_PRESS_BY_ROOM } else { '1' }
$env:VICTORY_ALLOCATOR_TRIM = if ($env:VICTORY_ALLOCATOR_TRIM) { $env:VICTORY_ALLOCATOR_TRIM } else { '1' }
$env:VICTORY_COMPOSE = '1'
$env:VICTORY_WAIT_RESIDENT = '0'
$env:VICTORY_PORT_CONSTANTS = if ($env:VICTORY_PORT_CONSTANTS) { $env:VICTORY_PORT_CONSTANTS } else { '0' }
$env:VICTORY_GPU_RO_SKIP = if ($env:VICTORY_GPU_RO_SKIP) { $env:VICTORY_GPU_RO_SKIP } else { '1' }
$env:VICTORY_PORT_CBV = '0'
$env:VICTORY_PORT_GUARD = '1'
$env:VICTORY_PORT_GUARD_PLAN = '1'
$env:VICTORY_PORT_JOURNAL = '1'

$env:VICTORY_WIDE_BACK = '1'
$env:VICTORY_CARD_REHASH_RUNS = '1'
$env:VICTORY_JOIN_COPIES = '1'
$env:VICTORY_INDIRECT_WINDOW = '1'
$env:VICTORY_RELAY_COPY = '1'
$env:VICTORY_INDIRECT_BATCH = '2'
$env:VICTORY_MAP_THREADS = '1'
$env:VICTORY_TITLE_PRIORITIES = '0'
$env:VICTORY_CARD_AWAKE = if ($env:VICTORY_CARD_AWAKE) { $env:VICTORY_CARD_AWAKE } else { '0' }
$env:VICTORY_SHOW_AFTER = if ($env:VICTORY_SHOW_AFTER) { $env:VICTORY_SHOW_AFTER } else { '1' }
$env:VICTORY_THIN = '1'
$env:VICTORY_JOIN_PARTS = if ($env:VICTORY_JOIN_PARTS) { $env:VICTORY_JOIN_PARTS } else { '16' }
$env:VICTORY_JOIN_LISTS = if ($env:VICTORY_JOIN_LISTS) { $env:VICTORY_JOIN_LISTS } else { '64' }
$env:VICTORY_UPLOAD_AHEAD = '1'
$env:VICTORY_RECYCLE_LANDED_EARLY = '1'
$env:VICTORY_READBACK_POOL = '1'

if ($Quality) {
    $env:VICTORY_RELAY = '1'
    $env:VICTORY_CARD_STEPS = '0'
    $env:VICTORY_TEXTURE_NO_WAIT = '0'
    $modeLabel = 'Quality'
} else {
    $env:VICTORY_RELAY = '2'
    $env:VICTORY_CARD_STEPS = '2'
    $env:VICTORY_TEXTURE_NO_WAIT = '1'
    $modeLabel = 'Fast-Lossless'
}

$env:VICTORY_UPSCALER = '6'
$env:VICTORY_RENDER_SCALE = ([string]$Scale).Replace(',', '.')

# 7. Offline PSO Pre-Warm Mode
if ($WarmOnly) {
    Remove-Item Env:VICTORY_DLSS, Env:VICTORY_DLSS_MODE, Env:VICTORY_DLSS_4K, Env:VICTORY_HOST_FSR, Env:VICTORY_UPSCALE_MODE, Env:VICTORY_NATIVE_FG, Env:VICTORY_FRAMEGEN, Env:VICTORY_FRAMEGEN_X, Env:VICTORY_FSR_FRAMEGEN -ErrorAction SilentlyContinue
    $knownPipes = Join-Path $CacheDir 'pipelines\known-pipelines.bin'
    if (-not (Test-Path -LiteralPath $knownPipes)) {
        Write-Host "[VIctory] No recorded known-pipelines.bin yet in $CacheDir. Start the game once first (early-pipelines are compiled automatically during loading), then run Warm-Shaders-Only.bat after driver updates." -ForegroundColor Yellow
        exit 0
    }
    $warmArgs = @('warm')
    if (-not $WarmAll) { $warmArgs += '--used' }
    Write-Host "[VIctory] Pre-warming PSOs for GPU '$($Gpu.Name)' ($($Gpu.VramMB) MB) in '$CacheDir'..." -ForegroundColor Cyan
    Push-Location $BundleRoot
    try {
        & $ExePath @warmArgs
        exit $LASTEXITCODE
    } finally {
        Pop-Location
    }
}

# 8. F1 In-Game Menu Settings & Upscaler / Frame Generation Resolution
$SettingsFile = if ($env:VICTORY_MENU_FILE) { $env:VICTORY_MENU_FILE } else { Join-Path $SettingsDir 'menu-settings.txt' }
$menuUpscaler = ''
$menuUpscaleMode = ''
$menuFrameGen = ''
$menuFgType = ''
if (-not $IgnoreMenuSettings -and (Test-Path -LiteralPath $SettingsFile)) {
    foreach ($line in Get-Content -LiteralPath $SettingsFile) {
        if ($line -notmatch '^\s*(VICTORY_[A-Z0-9_]+)\s*=\s*(.*?)\s*$') { continue }
        $k = $Matches[1]; $v = $Matches[2]
        if ($k -eq 'VICTORY_MENU_CONSOLE') {
            if (-not $PSBoundParameters.ContainsKey('Console') -and $v -in @('series-s', 'series-x')) { $Console = $v }
        } elseif ($k -eq 'VICTORY_OUTPUT') {
            if (-not $PSBoundParameters.ContainsKey('Output') -and $v) { $Output = $v; $env:VICTORY_OUTPUT = $v }
        } elseif ($k -eq 'VICTORY_RENDER_SCALE') {
            if (-not $PSBoundParameters.ContainsKey('Scale') -and $v) { $env:VICTORY_RENDER_SCALE = $v }
        } elseif ($k -eq 'VICTORY_MENU_UPSCALER') {
            $menuUpscaler = $v
        } elseif ($k -eq 'VICTORY_MENU_UPSCALE_MODE') {
            $menuUpscaleMode = $v
        } elseif ($k -eq 'VICTORY_MENU_FRAMEGEN') {
            $menuFrameGen = $v
        } elseif ($k -eq 'VICTORY_MENU_FG_TYPE') {
            $menuFgType = $v
        } elseif ($k -eq 'VICTORY_DLSS_PRESET') {
            if ($v) { $env:VICTORY_DLSS_PRESET = $v } else { Remove-Item Env:VICTORY_DLSS_PRESET -ErrorAction SilentlyContinue }
        } elseif ($v) {
            Set-Item "Env:$k" $v
        } else {
            Remove-Item "Env:$k" -ErrorAction SilentlyContinue
        }
    }
}

$activeUpscaler = 'native'
$activeMode = $UpscaleMode.ToLowerInvariant()
if ($PSBoundParameters.ContainsKey('Upscaler')) {
    $u = $Upscaler.ToLowerInvariant()
    $activeUpscaler = if ($u -eq 'off') { 'native' } else { $u }
    if (-not $PSBoundParameters.ContainsKey('UpscaleMode') -and $menuUpscaleMode) {
        $activeMode = $menuUpscaleMode.ToLowerInvariant()
    }
} elseif ($menuUpscaler -in @('native', 'dlss', 'fsr')) {
    $activeUpscaler = $menuUpscaler
    if ($menuUpscaleMode) { $activeMode = $menuUpscaleMode.ToLowerInvariant() }
}
if ($activeMode -eq 'ultra-performance') { $activeMode = 'ultraperformance' }

if ($activeUpscaler -eq 'dlss' -and $Gpu.Vendor -ne 'NVIDIA') {
    Write-Host "[VIctory] Non-NVIDIA GPU detected ('$($Gpu.Name)') - switching upscaler from DLSS to AMD FSR 3.1 ($activeMode)." -ForegroundColor Yellow
    $activeUpscaler = 'fsr'
}

$activeFg = if ($PSBoundParameters.ContainsKey('FrameGen')) {
    $FrameGen
} elseif ($menuFrameGen -match '^\d+$') {
    [int]$menuFrameGen
} else {
    $FrameGen
}

$activeFgType = if ($PSBoundParameters.ContainsKey('FgType')) {
    $FgType.ToLowerInvariant()
} elseif ($menuFgType -in @('auto', 'dlss', 'fsr')) {
    $menuFgType.ToLowerInvariant()
} else {
    $FgType.ToLowerInvariant()
}

if ($activeFg -ge 2) {
    if ($activeFgType -eq 'auto') {
        if ($Gpu.Vendor -eq 'NVIDIA' -and $Gpu.Name -match 'RTX\s*[45]\d\d\d') {
            $activeFgType = 'dlss'
        } else {
            $activeFgType = 'fsr'
        }
    } elseif ($activeFgType -eq 'dlss' -and ($Gpu.Vendor -ne 'NVIDIA' -or $Gpu.Name -notmatch 'RTX\s*[45]\d\d\d')) {
        Write-Host "[VIctory] GPU '$($Gpu.Name)' does not support hardware DLSS FrameGen - switching to FSR 3 FrameGen (2X)." -ForegroundColor Yellow
        $activeFgType = 'fsr'
    }
    if ($activeFgType -eq 'fsr' -and $activeFg -gt 2) { $activeFg = 2 }
    if ($activeFgType -eq 'dlss' -and $Gpu.Name -match 'RTX\s*40\d\d' -and $activeFg -gt 2) { $activeFg = 2 }
}

if ($PSBoundParameters.ContainsKey('DlssPreset')) {
    if ($DlssPreset -and $DlssPreset -ne 'default') {
        $env:VICTORY_DLSS_PRESET = $DlssPreset.ToLowerInvariant()
    } else {
        Remove-Item Env:VICTORY_DLSS_PRESET -ErrorAction SilentlyContinue
    }
}

$slCandidates = @(
    $StreamlineDir,
    $env:VICTORY_STREAMLINE_DIR,
    (Join-Path $BundleRoot 'nvidia-sdk\Streamline\bin\x64'),
    (Join-Path $ExeDir 'nvidia-sdk\Streamline\bin\x64')
)
$resolvedSlDir = $slCandidates | Where-Object { $_ -and (Test-Path -LiteralPath (Join-Path $_ 'sl.interposer.dll')) } | Select-Object -First 1
if (-not $resolvedSlDir -and -not $DryRun -and ($activeUpscaler -eq 'dlss' -or ($activeFg -ge 2 -and $activeFgType -eq 'dlss'))) {
    $getSl = Join-Path $BundleRoot 'scripts\get-nvidia-sdks.ps1'
    if (Test-Path -LiteralPath $getSl) {
        try { & $getSl } catch {}
        $resolvedSlDir = $slCandidates | Where-Object { $_ -and (Test-Path -LiteralPath (Join-Path $_ 'sl.interposer.dll')) } | Select-Object -First 1
    }
}
if ($resolvedSlDir) { $env:VICTORY_STREAMLINE_DIR = (Resolve-Path -LiteralPath $resolvedSlDir).Path }

$ffxCandidates = @(
    $FidelityFxDir,
    $env:VICTORY_FIDELITYFX_DIR,
    (Join-Path $BundleRoot 'amd-sdk\FidelityFX\bin'),
    (Join-Path $ExeDir 'amd-sdk\FidelityFX\bin')
)
$resolvedFfxDir = $ffxCandidates | Where-Object { $_ -and (Test-Path -LiteralPath (Join-Path $_ 'amd_fidelityfx_upscaler_dx12.dll')) } | Select-Object -First 1
if (-not $resolvedFfxDir -and -not $DryRun -and ($activeUpscaler -eq 'fsr' -or ($activeFg -ge 2 -and $activeFgType -eq 'fsr'))) {
    $getFsr = Join-Path $BundleRoot 'scripts\get-amd-fsr.ps1'
    if (Test-Path -LiteralPath $getFsr) {
        try { & $getFsr } catch {}
        $resolvedFfxDir = $ffxCandidates | Where-Object { $_ -and (Test-Path -LiteralPath (Join-Path $_ 'amd_fidelityfx_upscaler_dx12.dll')) } | Select-Object -First 1
    }
}
if ($resolvedFfxDir) { $env:VICTORY_FIDELITYFX_DIR = (Resolve-Path -LiteralPath $resolvedFfxDir).Path }

$upscaleSummary = "Native 1.0 ($($env:VICTORY_OUTPUT))"
$fgSummary = 'OFF'
if ($activeUpscaler -in @('dlss', 'fsr') -or $activeFg -ge 2) {
    Remove-Item Env:VICTORY_UPSCALER, Env:VICTORY_RENDER_SCALE, Env:VICTORY_FFX_SCALE, Env:VICTORY_FSR, Env:VICTORY_FSR_4K, Env:VICTORY_DLSS_4K, Env:VICTORY_DLSS, Env:VICTORY_DLSS_MODE, Env:VICTORY_HOST_FSR, Env:VICTORY_UPSCALE_MODE, Env:VICTORY_NATIVE_FG -ErrorAction SilentlyContinue
    $env:VICTORY_OUTPUT = $Output
    if ($activeUpscaler -eq 'dlss') {
        $env:VICTORY_DLSS = '1'
        $env:VICTORY_DLSS_MODE = $activeMode
        $upscaleSummary = "DLSS $activeMode"
    } elseif ($activeUpscaler -eq 'fsr') {
        $env:VICTORY_HOST_FSR = '1'
        $env:VICTORY_UPSCALE_MODE = $activeMode
        $upscaleSummary = "FSR 3.1 $activeMode"
    } else {
        $env:VICTORY_NATIVE_FG = '1'
        $upscaleSummary = "Native 1.0 ($Output)"
    }

    if ($activeFg -ge 2) {
        if ($activeFgType -eq 'dlss') {
            $env:VICTORY_FRAMEGEN = '1'
            $env:VICTORY_FRAMEGEN_X = "$activeFg"
            Remove-Item Env:VICTORY_FSR_FRAMEGEN -ErrorAction SilentlyContinue
        } else {
            Remove-Item Env:VICTORY_FRAMEGEN -ErrorAction SilentlyContinue
            $env:VICTORY_FSR_FRAMEGEN = '1'
            $env:VICTORY_FRAMEGEN_X = "$activeFg"
        }
        $fgSummary = "${activeFg}X ($($activeFgType.ToUpperInvariant()))"
    } else {
        Remove-Item Env:VICTORY_FRAMEGEN, Env:VICTORY_FRAMEGEN_X, Env:VICTORY_FSR_FRAMEGEN -ErrorAction SilentlyContinue
    }
    if (-not $env:VICTORY_TEXTURE_ROOM_PERCENT) {
        $env:VICTORY_TEXTURE_ROOM_PERCENT = if ($activeFg -ge 2) { '80' } else { '86' }
    }
} else {
    Remove-Item Env:VICTORY_DLSS, Env:VICTORY_DLSS_MODE, Env:VICTORY_DLSS_4K, Env:VICTORY_HOST_FSR, Env:VICTORY_UPSCALE_MODE, Env:VICTORY_NATIVE_FG, Env:VICTORY_FRAMEGEN, Env:VICTORY_FRAMEGEN_X, Env:VICTORY_FSR_FRAMEGEN -ErrorAction SilentlyContinue
}

Remove-Item Env:VICTORY_MENU_DLSS -ErrorAction SilentlyContinue
$env:VICTORY_MENU_UPSCALER = $activeUpscaler
$env:VICTORY_MENU_UPSCALE_MODE = $activeMode
$env:VICTORY_MENU_FRAMEGEN = "$activeFg"
$env:VICTORY_MENU_FG_TYPE = $activeFgType
$env:VICTORY_MENU_CONSOLE = $Console
$env:VICTORY_MENU_FILE = $SettingsFile
$env:VICTORY_MENU_PLAY = $PSCommandPath
$menuArgs = @("-TitleExe '$($ResolvedTitleExe -replace "'", "''")'", "-CacheDir '$($CacheDir -replace "'", "''")'", "-DataDir '$($DataDir -replace "'", "''")'")
if ($Quality) { $menuArgs += '-Quality' }
if ($SmoothMotion) { $menuArgs += '-SmoothMotion' }
$env:VICTORY_MENU_ARGS = $menuArgs -join ' '

$LogBase = if ($DryRun) { 'victory.dryrun' } else { 'victory' }
$LogPath = Join-Path $LogDir "$LogBase.log"
$ErrPath = Join-Path $LogDir "$LogBase.err.log"
if (-not $env:VICTORY_TELEMETRY_JSONL) {
    $env:VICTORY_TELEMETRY_JSONL = Join-Path $LogDir "$LogBase.telemetry.jsonl"
}

$LaunchExe = $ExePath
if ($SmoothMotion) {
    $smPath = Join-Path $ExeDir 'victory_sm.exe'
    if (-not (Test-Path -LiteralPath $smPath) -or (Get-Item -LiteralPath $smPath).Length -ne (Get-Item -LiteralPath $ExePath).Length) {
        Copy-Item -LiteralPath $ExePath -Destination $smPath -Force
    }
    $LaunchExe = $smPath
}

Write-Host "============================================================================" -ForegroundColor DarkCyan
Write-Host " VIctory-Ultra (P13 Release | Translator v30)" -ForegroundColor Cyan
Write-Host " GPU     : $($Gpu.Name) ($($Gpu.VramMB) MB) -> $vramTierLabel"
Write-Host " Profile : $modeLabel | Console: $Console | Render: $upscaleSummary | FrameGen: $fgSummary"
Write-Host " Threads : Thin=$($env:VICTORY_THIN_THREADS) | Wide=$($env:VICTORY_WIDE_THREADS) | PipeWorkers=$($env:VICTORY_PIPELINE_WORKERS) (WarmCache=$HasWarmLibrary)"
Write-Host " Title   : $ResolvedTitleExe"
Write-Host " Saves   : $DataDir"
Write-Host " Cache   : $CacheDir"
Write-Host " Hotkeys : F1 Menu | F2/MMB Mouse Lock | Esc Unlock | F7/F8 Sensitivity"
Write-Host "============================================================================" -ForegroundColor DarkCyan

$argList = @('run')
if (-not $DryRun) { $argList += '--execute' }
$argList += @('--console', $Console, $ResolvedTitleExe)

$proc = Start-Process -FilePath $LaunchExe `
    -ArgumentList $argList `
    -WorkingDirectory $BundleRoot `
    -RedirectStandardOutput $LogPath `
    -RedirectStandardError $ErrPath `
    -PassThru `
    -WindowStyle Normal
$null = $proc.Handle
try { $proc.PriorityClass = 'AboveNormal' } catch {}

if ($DryRun) {
    $proc.WaitForExit()
    $exitCode = [int]$proc.ExitCode
    Write-Host "[VIctory] DryRun exit code: $exitCode"
    exit $exitCode
}

Start-Sleep -Seconds 2
if ($proc.HasExited) {
    Write-Host "[VIctory] victory.exe exited early with code $($proc.ExitCode):" -ForegroundColor Red
    if (Test-Path -LiteralPath $LogPath) { Get-Content -LiteralPath $LogPath -Tail 25 }
    if (Test-Path -LiteralPath $ErrPath) { Get-Content -LiteralPath $ErrPath -Tail 25 }
    exit $proc.ExitCode
}

Write-Host "[VIctory] Launched victory.exe PID=$($proc.Id) (AboveNormal). Log: $LogPath" -ForegroundColor Green
