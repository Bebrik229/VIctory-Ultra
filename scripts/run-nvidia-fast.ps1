<#
.SYNOPSIS
    Launches VIctory-NVIDIA-Hybrid with NVIDIA 12 GB + Native Barriers + Multi-Core Ports 1/6/7 (PORT_CBV=0 NVIDIA color fix).
.DESCRIPTION
    Portable launcher derived from run-cgbj-fast.ps1.
    Supports optional overrides while defaulting to local D:\gta6-re\... paths when present.
#>
param(
    [string]$RepoRoot = '',
    [string]$TitleExe = '',
    [string]$CacheDir = '',
    [ValidateSet('series-s', 'series-x')]
    [string]$Console = 'series-s',
    [ValidateSet('1280x720', '1664x936', '1920x1080', '2560x1440', '3840x2160')]
    [string]$Output = '1920x1080',
    [double]$Scale = 1.0,
    [ValidateSet('off', 'quality', 'balanced', 'performance', 'ultra-performance')]
    [string]$Dlss = 'off',
    [string]$DlssDir = '',
    [switch]$Quality,
    [switch]$Hair,
    [switch]$SmoothMotion,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'

$LocalRepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$ExePath = $null
if (-not $RepoRoot) {
    $standaloneExe = Join-Path $LocalRepoRoot 'victory.exe'
    $localExe = Join-Path $LocalRepoRoot 'target\release\victory.exe'
    $cargoTargetExe = if ($env:CARGO_TARGET_DIR) { Join-Path $env:CARGO_TARGET_DIR 'release\victory.exe' } else { $null }
    $fallbackRepo = 'D:\gta6-re\vicky-cgbj'
    $fallbackExe = Join-Path $fallbackRepo 'target\release\victory.exe'
    if (Test-Path $standaloneExe) {
        $RepoRoot = $LocalRepoRoot
        $ExePath = $standaloneExe
    } elseif (Test-Path $localExe) {
        $RepoRoot = $LocalRepoRoot
    } elseif ($cargoTargetExe -and (Test-Path $cargoTargetExe)) {
        $RepoRoot = $LocalRepoRoot
        $ExePath = $cargoTargetExe
    } elseif (Test-Path $fallbackExe) {
        $RepoRoot = $fallbackRepo
        Write-Host "[run-nvidia-fast] Using existing build at $RepoRoot (build this repo with: cargo build --release -j 1 -p victory)" -ForegroundColor Yellow
    } else {
        $RepoRoot = $LocalRepoRoot
    }
} else {
    $RepoRoot = (Resolve-Path $RepoRoot).Path
}

if (-not $ExePath) {
    $ExePath = Join-Path $RepoRoot 'target\release\victory.exe'
}
$HashesFile = Join-Path $LocalRepoRoot 'scripts\rt_off_hashes.txt'
if (-not (Test-Path $HashesFile)) {
    $HashesFile = Join-Path $RepoRoot 'scripts\rt_off_hashes.txt'
}

if (-not (Test-Path $ExePath)) {
    throw "Missing victory.exe at $ExePath. Build first with: cargo build --release -j 1 -p victory"
}
$AgilityDir = Join-Path (Split-Path $ExePath) 'D3D12'
$AgilityCore = Join-Path $AgilityDir 'D3D12Core.dll'
if (-not (Test-Path $AgilityCore)) {
    $LegacyAgilityDir = Join-Path (Split-Path $ExePath) 'd3d12sdk'
    $LegacyAgilityCore = Join-Path $LegacyAgilityDir 'D3D12Core.dll'
    if (Test-Path $LegacyAgilityCore) {
        New-Item -ItemType Directory -Path $AgilityDir -Force | Out-Null
        Copy-Item -Path $LegacyAgilityCore -Destination $AgilityCore -Force
        $LegacyLayers = Join-Path $LegacyAgilityDir 'd3d12SDKLayers.dll'
        if (Test-Path $LegacyLayers) {
            Copy-Item -Path $LegacyLayers -Destination (Join-Path $AgilityDir 'd3d12SDKLayers.dll') -Force
        }
        Write-Host "[run-nvidia-fast] Copied Agility SDK from legacy d3d12sdk\ -> D3D12\" -ForegroundColor Yellow
    }
}
if (-not (Test-Path $AgilityCore)) {
    $AgilityScript = Join-Path $LocalRepoRoot 'scripts\get-agility-sdk.ps1'
    if (-not (Test-Path $AgilityScript)) {
        $AgilityScript = Join-Path $RepoRoot 'scripts\get-agility-sdk.ps1'
    }
    if (Test-Path $AgilityScript) {
        Write-Host "[run-nvidia-fast] Missing D3D12\D3D12Core.dll (would fail with 0x887E0003). Auto-fetching Agility SDK 1.619.6..." -ForegroundColor Yellow
        & $AgilityScript -OutDir $AgilityDir
    }
    if (-not (Test-Path $AgilityCore)) {
        throw "Missing $AgilityCore (D3D12_ERROR_INVALID_REDIST 0x887E0003). Run .\scripts\get-agility-sdk.ps1 first."
    }
}
if (-not (Test-Path $HashesFile)) {
    throw "Missing rt_off_hashes.txt at $HashesFile"
}

if (-not $TitleExe) {
    $candidates = @()
    if ($env:VICTORY_GAME_DIR) {
        $candidates += (Join-Path $env:VICTORY_GAME_DIR 'game_scarlett_master_nowd.exe')
        $candidates += (Join-Path $env:VICTORY_GAME_DIR 'game_scarlett_master.exe')
    }
    $localToml = Join-Path $RepoRoot 'victory.toml'
    if (Test-Path $localToml) {
        foreach ($line in Get-Content $localToml) {
            if ($line -match "^\s*game_dir\s*=\s*['""]([^'""]+)['""]") {
                $cfgDir = $Matches[1]
                $candidates += (Join-Path $cfgDir 'game_scarlett_master_nowd.exe')
                $candidates += (Join-Path $cfgDir 'game_scarlett_master.exe')
            }
        }
    }
    $candidates += 'E:\GTA6.Xbox.v1.0.2.1-CYBERLEEK\game_scarlett_master_nowd.exe'
    $candidates += 'E:\GTA6.Xbox.v1.0.2.1-CYBERLEEK\game_scarlett_master.exe'
    $TitleExe = ($candidates | Where-Object { Test-Path $_ } | Select-Object -First 1)
    if (-not $TitleExe) {
        $TitleExe = 'E:\GTA6.Xbox.v1.0.2.1-CYBERLEEK\game_scarlett_master_nowd.exe'
    }
}
if (-not (Test-Path $TitleExe)) {
    throw "Missing title executable at $TitleExe. Pass -TitleExe <path-to-game_scarlett_master.exe> or set VICTORY_GAME_DIR."
}

if (-not $CacheDir) {
    if ($env:VICTORY_CACHE_DIR) {
        $CacheDir = $env:VICTORY_CACHE_DIR
    } elseif (Test-Path 'D:\victory-data\cache-cgbj-fast') {
        $CacheDir = 'D:\victory-data\cache-cgbj-fast'
    } elseif (Test-Path 'D:\victory-data\cache-cgbj-mc') {
        $CacheDir = 'D:\victory-data\cache-cgbj-mc'
    } else {
        $CacheDir = Join-Path $env:LOCALAPPDATA 'VIctory\cache-nvidia'
    }
}

$LogDir = if (Test-Path 'D:\gta6-re') {
    'D:\gta6-re'
} else {
    Join-Path $env:LOCALAPPDATA 'VIctory\logs'
}
if (-not (Test-Path $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}
$LogBase = if ($DryRun) { 'run-nvidia-fast.dryrun' } else { 'run-nvidia-fast' }
$LogPath = Join-Path $LogDir "$LogBase.log"
$ErrPath = Join-Path $LogDir "$LogBase.err.log"
$TelemetryPath = Join-Path $LogDir "$LogBase.telemetry.jsonl"
if (-not $env:VICTORY_TELEMETRY_JSONL) {
    $env:VICTORY_TELEMETRY_JSONL = $TelemetryPath
}

$hashes = @(
    Get-Content $HashesFile |
        ForEach-Object { $_ -split ',' } |
        ForEach-Object { $_.Trim() } |
        Where-Object { $_ -and -not $_.StartsWith('#') }
)
if ($hashes.Count -eq 0) {
    throw "No pipeline hashes parsed from $HashesFile"
}

$env:VICTORY_LOG = 'info'
$env:XCL_NETWORK = '0'
$env:VICTORY_D3D12_ADAPTER = 'NVIDIA'
$env:VICTORY_CACHE_DIR = $CacheDir
if (-not $env:VICTORY_DATA_DIR -and (Test-Path 'D:\victory-data\data')) {
    $env:VICTORY_DATA_DIR = 'D:\victory-data\data'
}

$env:VICTORY_OUTPUT = $Output
$env:VICTORY_FRAME_INTERVAL_MS = if ($env:VICTORY_FRAME_INTERVAL_MS) { $env:VICTORY_FRAME_INTERVAL_MS } else { '0' } # 0 = uncapped FPS (set 16.667 for 60 Hz, off for title 30 Hz)
$env:VICTORY_PANEL = if ($env:VICTORY_PANEL) { $env:VICTORY_PANEL } else { '0' }
$env:VICTORY_PC_CONTROLS = if ($env:VICTORY_PC_CONTROLS) { $env:VICTORY_PC_CONTROLS } else { '1' }
$env:VICTORY_MOUSE_LOOK = if ($env:VICTORY_MOUSE_LOOK) { $env:VICTORY_MOUSE_LOOK } else { '1' }
$env:VICTORY_MOUSE_SENS = if ($env:VICTORY_MOUSE_SENS) { $env:VICTORY_MOUSE_SENS } else { '1.0' }
$env:VICTORY_MOUSE_INVERT_Y = if ($env:VICTORY_MOUSE_INVERT_Y) { $env:VICTORY_MOUSE_INVERT_Y } else { '0' }

$env:VICTORY_UPSCALER = '6'
$env:VICTORY_RENDER_SCALE = ([string]$Scale).Replace(',', '.')
$env:VICTORY_SLOT_REMAP = '1'
$env:VICTORY_HEAP_BANKS = '3'
$env:VICTORY_BVH_MISS = '1'
$env:VICTORY_NAN_SCRUB = if ($env:VICTORY_NAN_SCRUB) { $env:VICTORY_NAN_SCRUB } else { '1' }

$env:VICTORY_AMBIENT = if ($env:VICTORY_AMBIENT) { $env:VICTORY_AMBIENT } else { '0.8' }
$env:VICTORY_AMBIENT_AIR = if ($env:VICTORY_AMBIENT_AIR) { $env:VICTORY_AMBIENT_AIR } else { '2.0' }
$env:VICTORY_AMBIENT_REFLECT = if ($env:VICTORY_AMBIENT_REFLECT) { $env:VICTORY_AMBIENT_REFLECT } else { '1.0' }
$env:VICTORY_AMBIENT_MOST = '2'
$env:VICTORY_AMBIENT_MARCH = if ($env:VICTORY_AMBIENT_MARCH) { $env:VICTORY_AMBIENT_MARCH } else { '1' }
$env:VICTORY_HAIR = if ($env:VICTORY_HAIR) { $env:VICTORY_HAIR } else { '1' }
$env:VICTORY_WATER_LIGHT = if ($env:VICTORY_WATER_LIGHT) { $env:VICTORY_WATER_LIGHT } else { '1' }
$env:VICTORY_WET_WEATHERING = if ($env:VICTORY_WET_WEATHERING) { $env:VICTORY_WET_WEATHERING } else { '1' }
$env:VICTORY_SKIN_WEATHERING = if ($env:VICTORY_SKIN_WEATHERING) { $env:VICTORY_SKIN_WEATHERING } else { '1' }
$env:VICTORY_DOF = if ($env:VICTORY_DOF) { $env:VICTORY_DOF } else { '1' }
$env:VICTORY_ACTIVATE_RAYS = if ($env:VICTORY_ACTIVATE_RAYS) { $env:VICTORY_ACTIVATE_RAYS } else { '1' }

$env:VICTORY_SKIP_PIPELINES = if ($env:VICTORY_SKIP_PIPELINES) { $env:VICTORY_SKIP_PIPELINES } else { 'none' }
$env:VICTORY_PIPELINE_WAIT_MS = '25'
$env:VICTORY_PIPELINE_WORKERS = '4'
$env:VICTORY_PLACED_ORDER = '1'
$env:VICTORY_NATIVE_BARRIERS = if ($env:VICTORY_NATIVE_BARRIERS) { $env:VICTORY_NATIVE_BARRIERS } else { 'targeted' }
Remove-Item Env:VICTORY_BARRIER_TEST -ErrorAction SilentlyContinue

$env:VICTORY_PORT_RT = if ($env:VICTORY_PORT_RT) { $env:VICTORY_PORT_RT } else { '1' }
$env:VICTORY_REAPER = if ($env:VICTORY_REAPER) { $env:VICTORY_REAPER } else { '1' }
$env:VICTORY_COPY_AHEAD = if ($env:VICTORY_COPY_AHEAD) { $env:VICTORY_COPY_AHEAD } else { '0' }
$env:VICTORY_PRELUDE_POOL = if ($env:VICTORY_PRELUDE_POOL) { $env:VICTORY_PRELUDE_POOL } else { '1' }
$env:VICTORY_SECTION_MB = if ($env:VICTORY_SECTION_MB) { $env:VICTORY_SECTION_MB } else { '2' }
$env:VICTORY_THIN_THREADS = if ($env:VICTORY_THIN_THREADS) { $env:VICTORY_THIN_THREADS } else { '8' }
$env:VICTORY_RT_SKIP_DEAD = if ($env:VICTORY_RT_SKIP_DEAD) { $env:VICTORY_RT_SKIP_DEAD } else { '0' }
$env:VICTORY_BVH_NO_HIT = if ($env:VICTORY_BVH_NO_HIT) { $env:VICTORY_BVH_NO_HIT } else { '1' }
$env:VICTORY_PROBE_RAYS = if ($env:VICTORY_PROBE_RAYS) { $env:VICTORY_PROBE_RAYS } else { '1' }
$env:VICTORY_SAMPLERS_MADE = if ($env:VICTORY_SAMPLERS_MADE) { $env:VICTORY_SAMPLERS_MADE } else { '0' }
$env:VICTORY_LIBRARY_STATIC_SAMPLERS = if ($env:VICTORY_LIBRARY_STATIC_SAMPLERS) { $env:VICTORY_LIBRARY_STATIC_SAMPLERS } else { '1' }
$env:VICTORY_D3D12_BACKGROUND_LOW = if ($env:VICTORY_D3D12_BACKGROUND_LOW) { $env:VICTORY_D3D12_BACKGROUND_LOW } else { '1' }
$env:VICTORY_MOTION_BLUR_OFF = if ($env:VICTORY_MOTION_BLUR_OFF) { $env:VICTORY_MOTION_BLUR_OFF } else { '0' }
$env:VICTORY_TABLE_MEMO = if ($env:VICTORY_TABLE_MEMO) { $env:VICTORY_TABLE_MEMO } else { '1' }
$env:VICTORY_TABLE_MEMO_SLOTS = if ($env:VICTORY_TABLE_MEMO_SLOTS) { $env:VICTORY_TABLE_MEMO_SLOTS } else { '1' }
$env:VICTORY_TABLE_NAMED_ONLY = if ($env:VICTORY_TABLE_NAMED_ONLY) { $env:VICTORY_TABLE_NAMED_ONLY } else { '1' }
$env:VICTORY_LIST_HOLD = if ($env:VICTORY_LIST_HOLD) { $env:VICTORY_LIST_HOLD } else { '1' }
$env:VICTORY_QUEUE_MARKS = if ($env:VICTORY_QUEUE_MARKS) { $env:VICTORY_QUEUE_MARKS } else { '1' }
$env:VICTORY_LIST_ALIAS_EXACT = if ($env:VICTORY_LIST_ALIAS_EXACT) { $env:VICTORY_LIST_ALIAS_EXACT } else { '1' }
$env:VICTORY_BIND_FILTER = if ($env:VICTORY_BIND_FILTER) { $env:VICTORY_BIND_FILTER } else { '1' }
$env:VICTORY_BIND_SAME = if ($env:VICTORY_BIND_SAME) { $env:VICTORY_BIND_SAME } else { '0' }
$env:VICTORY_HEAP_SYNC = if ($env:VICTORY_HEAP_SYNC) { $env:VICTORY_HEAP_SYNC } else { '1' }
$env:VICTORY_TEXTURE_STAGE_MS = if ($env:VICTORY_TEXTURE_STAGE_MS) { $env:VICTORY_TEXTURE_STAGE_MS } else { '1' }
$env:VICTORY_TEXTURE_CATCHUP = if ($env:VICTORY_TEXTURE_CATCHUP) { $env:VICTORY_TEXTURE_CATCHUP } else { '0' }
$env:VICTORY_HEAP_RECHECK = if ($env:VICTORY_HEAP_RECHECK) { $env:VICTORY_HEAP_RECHECK } else { '0' }
$env:VICTORY_CLEAN_STAMP = if ($env:VICTORY_CLEAN_STAMP) { $env:VICTORY_CLEAN_STAMP } else { '0' }
$env:VICTORY_SKIP_UNUSED_STAMPS = if ($env:VICTORY_SKIP_UNUSED_STAMPS) { $env:VICTORY_SKIP_UNUSED_STAMPS } else { '1' }
$env:VICTORY_ASK_SPREAD = if ($env:VICTORY_ASK_SPREAD) { $env:VICTORY_ASK_SPREAD } else { '0' }
$env:VICTORY_GUARD_REST = if ($env:VICTORY_GUARD_REST) { $env:VICTORY_GUARD_REST } else { '1' }
$env:VICTORY_E5_ALPHA_ONE = if ($env:VICTORY_E5_ALPHA_ONE) { $env:VICTORY_E5_ALPHA_ONE } else { '1' }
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
$env:VICTORY_REAPER_THREADS = if ($env:VICTORY_REAPER_THREADS) { $env:VICTORY_REAPER_THREADS } else { '4' }
$env:VICTORY_WIDE_THREADS = if ($env:VICTORY_WIDE_THREADS) { $env:VICTORY_WIDE_THREADS } else { '8' }
$env:VICTORY_VIEW_THREADS = if ($env:VICTORY_VIEW_THREADS) { $env:VICTORY_VIEW_THREADS } else { '8' }
$env:VICTORY_WAIT_SPIN = if ($env:VICTORY_WAIT_SPIN) { $env:VICTORY_WAIT_SPIN } else { '100' }
$env:VICTORY_FILL_TITLE = if ($env:VICTORY_FILL_TITLE) { $env:VICTORY_FILL_TITLE } else { '0' }
$env:VICTORY_PIPELINE_BOOK = if ($env:VICTORY_PIPELINE_BOOK) { $env:VICTORY_PIPELINE_BOOK } else { '1' }
$env:VICTORY_HEAP_ROUND = if ($env:VICTORY_HEAP_ROUND) { $env:VICTORY_HEAP_ROUND } else { '0' }
$env:VICTORY_HEAP_RESCAN_FRAMES = if ($env:VICTORY_HEAP_RESCAN_FRAMES) { $env:VICTORY_HEAP_RESCAN_FRAMES } else { '0' }
$env:VICTORY_LATE_WAIT_LISTS = if ($env:VICTORY_LATE_WAIT_LISTS) { $env:VICTORY_LATE_WAIT_LISTS } else { '1024' }
$env:VICTORY_BAKE_TEXTURES_MS = if ($env:VICTORY_BAKE_TEXTURES_MS) { $env:VICTORY_BAKE_TEXTURES_MS } else { '10000' }

$env:VICTORY_LEVELS_ON_DEMAND = '0'
$env:VICTORY_CARD_BUFFERS_MIN_KB = if ($env:VICTORY_CARD_BUFFERS_MIN_KB) { $env:VICTORY_CARD_BUFFERS_MIN_KB } else { '64' }
$env:VICTORY_CARD_BUFFERS_MIN_MB = if ($env:VICTORY_CARD_BUFFERS_MIN_MB) { $env:VICTORY_CARD_BUFFERS_MIN_MB } else { '1' }
$env:VICTORY_CARD_BUFFERS_MB = if ($env:VICTORY_CARD_BUFFERS_MB) { $env:VICTORY_CARD_BUFFERS_MB } else { '1024' }
$env:VICTORY_SPARE_BLOCKS = if ($env:VICTORY_SPARE_BLOCKS) { $env:VICTORY_SPARE_BLOCKS } else { '4' }
$env:VICTORY_WC_NO_BACK = if ($env:VICTORY_WC_NO_BACK) { $env:VICTORY_WC_NO_BACK } else { '1' }
$env:VICTORY_WC_NO_BACK_MIN_KB = if ($env:VICTORY_WC_NO_BACK_MIN_KB) { $env:VICTORY_WC_NO_BACK_MIN_KB } else { '1024' }
$env:VICTORY_WATCH_XMEM_ALLOC = if ($env:VICTORY_WATCH_XMEM_ALLOC) { $env:VICTORY_WATCH_XMEM_ALLOC } else { '1' }
$env:VICTORY_SWEEP_PRESS_BY_ROOM = if ($env:VICTORY_SWEEP_PRESS_BY_ROOM) { $env:VICTORY_SWEEP_PRESS_BY_ROOM } else { '1' }
$env:VICTORY_ALLOCATOR_TRIM = if ($env:VICTORY_ALLOCATOR_TRIM) { $env:VICTORY_ALLOCATOR_TRIM } else { '1' }
$env:VICTORY_COMPOSE = '1'
$env:VICTORY_WAIT_RESIDENT = '0'
$env:VICTORY_PORT_CONSTANTS = if ($env:VICTORY_PORT_CONSTANTS) { $env:VICTORY_PORT_CONSTANTS } else { '0' } # RTX 5070 A/B: PORT_CONSTANTS=1 drops 18.1 -> 8.8 fps
$env:VICTORY_PORT_CBV = '0' # NVIDIA 1M view-heap cap forces raw_twins=false; PORT_CBV=1 nulls non-256B CBVs -> B&W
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
    $mode = 'Quality (RELAY=1, CARD_STEPS=0, TEXTURE_NO_WAIT=0)'
} else {
    $env:VICTORY_RELAY = '2'
    $env:VICTORY_CARD_STEPS = '2'
    $env:VICTORY_TEXTURE_NO_WAIT = '1'
    $mode = 'Fast (RELAY=2, CARD_STEPS=2, TEXTURE_NO_WAIT=1)'
}

# The F1 menu's settings, saved in game: applied over the defaults above at every start
# (an empty value removes the variable). VICTORY_MENU_CONSOLE is -Console.
$SettingsFile = if ($env:VICTORY_MENU_FILE) { $env:VICTORY_MENU_FILE } else { Join-Path $env:LOCALAPPDATA 'victory\victory-hybrid-settings.txt' }
if (Test-Path $SettingsFile) {
    $applied = @()
    foreach ($line in Get-Content $SettingsFile) {
        if ($line -notmatch '^\s*(VICTORY_[A-Z0-9_]+)\s*=\s*(.*?)\s*$') { continue }
        $k = $Matches[1]
        $v = $Matches[2]
        if ($k -eq 'VICTORY_MENU_CONSOLE') {
            if ($v -in @('series-s', 'series-x')) { $Console = $v }
        } elseif ($v) {
            Set-Item "Env:$k" $v
        } else {
            Remove-Item "Env:$k" -ErrorAction SilentlyContinue
        }
        $applied += "$k=$v"
    }
    if ($applied.Count -gt 0) {
        Write-Host "[run-nvidia-fast] F1 menu settings from ${SettingsFile}: $($applied -join ' ')"
    }
}
# Native NVIDIA DLSS Super Resolution setup (after F1 settings so Console & preset stay consistent).
if ($PSBoundParameters.ContainsKey('Dlss') -and $Dlss -eq 'off') {
    Remove-Item Env:VICTORY_DLSS, Env:VICTORY_DLSS_4K -ErrorAction SilentlyContinue
}
$activeDlss = if ($Dlss -ne 'off') {
    $Dlss.ToLowerInvariant()
} elseif ($Console -eq 'series-s' -and $env:VICTORY_DLSS -and $env:VICTORY_DLSS -ne '0') {
    $env:VICTORY_DLSS.ToLowerInvariant()
} elseif ($Console -eq 'series-x' -and $env:VICTORY_DLSS_4K -and $env:VICTORY_DLSS_4K -ne '0') {
    $env:VICTORY_DLSS_4K.ToLowerInvariant()
} else {
    'off'
}
$dlssSummary = 'off'
if ($activeDlss -ne 'off') {
    $dlssCandidates = @()
    if ($DlssDir) { $dlssCandidates += $DlssDir }
    if ($env:VICTORY_DLSS_DIR) { $dlssCandidates += $env:VICTORY_DLSS_DIR }
    $dlssCandidates += (Split-Path -Parent $TitleExe)
    $dlssCandidates += (Split-Path -Parent $ExePath)
    $dlssCandidates += (Join-Path $LocalRepoRoot 'dlss')
    $resolvedDlssDir = $dlssCandidates |
        Where-Object { $_ -and (Test-Path (Join-Path $_ 'nvngx_dlss.dll')) } |
        Select-Object -First 1
    if ($DlssDir) {
        $env:VICTORY_DLSS_DIR = $DlssDir
    } elseif ($resolvedDlssDir) {
        $env:VICTORY_DLSS_DIR = $resolvedDlssDir
    }
    if (-not $resolvedDlssDir) {
        Write-Host "[run-nvidia-fast] Warning: nvngx_dlss.dll not found in game folder or -DlssDir; copy nvngx_dlss.dll next to the title exe or pass -DlssDir <folder>." -ForegroundColor Yellow
    }
    Remove-Item Env:VICTORY_UPSCALER, Env:VICTORY_RENDER_SCALE, Env:VICTORY_FFX_SCALE, Env:VICTORY_FSR, Env:VICTORY_FSR_4K, Env:VICTORY_FRAMEGEN -ErrorAction SilentlyContinue
    if ($Console -eq 'series-s') {
        $env:VICTORY_DLSS = $activeDlss
        Remove-Item Env:VICTORY_DLSS_4K -ErrorAction SilentlyContinue
    } else {
        $env:VICTORY_DLSS_4K = $activeDlss
        Remove-Item Env:VICTORY_DLSS, Env:VICTORY_OUTPUT -ErrorAction SilentlyContinue
    }
    $dlssDirLabel = if ($env:VICTORY_DLSS_DIR) { $env:VICTORY_DLSS_DIR } else { 'unset' }
    $dlssSummary = "$activeDlss (dir=$dlssDirLabel)"
}

# What the F1 menu shows and saves to, and how it starts this launcher again.
$env:VICTORY_MENU_CONSOLE = $Console
$env:VICTORY_MENU_FILE = $SettingsFile
$env:VICTORY_MENU_PLAY = $PSCommandPath
$menuArgs = @('-Console', $Console, '-Output', $Output, '-Scale', ([string]$Scale).Replace(',', '.'))
foreach ($name in @('TitleExe', 'RepoRoot', 'CacheDir', 'Dlss', 'DlssDir')) {
    if ($PSBoundParameters.ContainsKey($name)) {
        $value = (Get-Variable -Name $name -ValueOnly) -replace "'", "''"
        $menuArgs += @("-$name", "'$value'")
    }
}
if ($Quality) { $menuArgs += '-Quality' }
if ($Hair) { $menuArgs += '-Hair' }
if ($SmoothMotion) { $menuArgs += '-SmoothMotion' }
$env:VICTORY_MENU_ARGS = $menuArgs -join ' '

$LaunchExe = $ExePath
if ($SmoothMotion) {
    $smPath = Join-Path (Split-Path $ExePath) 'victory_sm.exe'
    if (-not (Test-Path $smPath) -or (Get-Item $smPath).LastWriteTime -lt (Get-Item $ExePath).LastWriteTime -or (Get-Item $smPath).Length -ne (Get-Item $ExePath).Length) {
        Copy-Item $ExePath $smPath -Force
    }
    $LaunchExe = $smPath
}

$outputSummary = if ($env:VICTORY_OUTPUT) { $env:VICTORY_OUTPUT } elseif ($activeDlss -ne 'off' -and $Console -eq 'series-x') { '3840x2160 (DLSS 4K)' } else { $Output }
$scaleSummary = if ($env:VICTORY_RENDER_SCALE) { $env:VICTORY_RENDER_SCALE } elseif ($activeDlss -ne 'off') { "dlss-$activeDlss" } else { ([string]$Scale).Replace(',', '.') }
Write-Host "[run-nvidia-fast] Mode: $mode | Console: $Console | Output: $outputSummary | Scale: $scaleSummary | DLSS: $dlssSummary | NativeBarriers: $($env:VICTORY_NATIVE_BARRIERS) | Ports: 6,7,RT (PORT_CONSTANTS=$($env:VICTORY_PORT_CONSTANTS), PORT_CBV=0, SECTION_MB=$($env:VICTORY_SECTION_MB)) | SmoothMotion: $($SmoothMotion.IsPresent) | SkipPipelines: $($hashes.Count) | Mouse: F2/MMB lock, Esc unlock, F7/F8 sens ($($env:VICTORY_MOUSE_SENS)) | F1 settings: $SettingsFile | Cache: $CacheDir | Log: $LogPath"

$argList = @('run')
if (-not $DryRun) { $argList += '--execute' }
$argList += @('--console', $Console, $TitleExe)

$proc = Start-Process -FilePath $LaunchExe `
    -ArgumentList $argList `
    -WorkingDirectory $RepoRoot `
    -RedirectStandardOutput $LogPath `
    -RedirectStandardError $ErrPath `
    -PassThru `
    -WindowStyle Normal
$null = $proc.Handle
try { $proc.PriorityClass = 'AboveNormal' } catch {}

if ($DryRun) {
    $proc.WaitForExit()
    $exitCode = [int]$proc.ExitCode
    Write-Host "[run-nvidia-fast] DryRun exit code: $exitCode"
    exit $exitCode
}

Start-Sleep -Seconds 2
if ($proc.HasExited) {
    Write-Host "[run-nvidia-fast] victory.exe exited early with code $($proc.ExitCode)!" -ForegroundColor Red
    if (Test-Path $LogPath) { Get-Content $LogPath -Tail 30 }
    if (Test-Path $ErrPath) { Get-Content $ErrPath -Tail 30 }
    exit $proc.ExitCode
}

Write-Host "[run-nvidia-fast] Launched victory.exe PID=$($proc.Id) (AboveNormal). Logs: $LogPath / $ErrPath | Telemetry: $($env:VICTORY_TELEMETRY_JSONL)"
