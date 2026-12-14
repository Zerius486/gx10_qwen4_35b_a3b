<#
.SYNOPSIS
One-click launcher for Qwen4-35B-A3B on Basalt (Windows x64 sm_120 & Windows on Arm sm_121).

.EXAMPLE
.\start_windows.ps1
.\start_windows.ps1 -Profile q8 -VisionMode off
.\start_windows.ps1 -DryRun
#>
[CmdletBinding()]
param(
    [ValidateSet("mix8", "q8")]
    [string]$Profile = "mix8",
    [string]$Model = "",
    [string]$BasaltDir = "",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8000,
    [ValidateSet("", "0", "dynamic", "cpu", "off")]
    [string]$VisionMode = "",
    [int]$MaxContext = 0,
    [int]$MaxRunning = 0,
    [string]$AllowedHosts = "",
    [switch]$NoAuth,
    [switch]$DryRun,
    [switch]$Help
)

$ErrorActionPreference = "Stop"

function Show-Usage {
    Write-Host @"
One-click launcher for Qwen4-35B-A3B on Basalt (Windows x64 sm_120 & Arm64 sm_121).

Usage:
  .\start_windows.ps1 [options]   (or double-click start_windows.bat)

Options:
  -Profile mix8|q8        Weight profile (default: mix8)
  -Model PATH             Explicit .basalt model path (overrides -Profile)
  -BasaltDir DIR          Path to basalt checkout or release archive folder
  -HostAddr ADDR          Bind address (default: 127.0.0.1)
  -Port PORT              HTTP port (default: 8000)
  -VisionMode MODE        0 | dynamic | cpu | off (default: 0 on >=96GiB RAM, else dynamic)
  -MaxContext N           Max context window (default: 262144 on >=96GiB RAM, else 65536)
  -MaxRunning N           Max concurrent slots (default: 8 on >=96GiB RAM, else 4)
  -AllowedHosts LIST      Comma-separated allowed Host headers
  -NoAuth                 Disable API key auth
  -DryRun                 Print resolved hardware profile and command without starting
  -Help                   Show this help message
"@
}

if ($Help) {
    Show-Usage
    exit 0
}

$RepoDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# 1. Prepend CUDA 13 runtime DLL directories to PATH (prevents 0xC0000135 missing DLL crash)
$CudaCandidates = @()
if ($env:CUDA_PATH) {
    $CudaCandidates += @(
        (Join-Path $env:CUDA_PATH "bin"),
        (Join-Path $env:CUDA_PATH "bin\x64"),
        (Join-Path $env:CUDA_PATH "bin\arm64")
    )
}
$CudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
if (Test-Path $CudaRoot) {
    $V13Dirs = Get-ChildItem -Path $CudaRoot -Directory -Filter "v13*" | Sort-Object Name -Descending
    foreach ($d in $V13Dirs) {
        $CudaCandidates += @(
            (Join-Path $d.FullName "bin"),
            (Join-Path $d.FullName "bin\x64"),
            (Join-Path $d.FullName "bin\arm64")
        )
    }
}
$PathParts = ($env:PATH -split ";") | Where-Object { $_ -ne "" }
$AddedCuda = @()
foreach ($c in ($CudaCandidates | Select-Object -Unique)) {
    if ((Test-Path $c) -and ($PathParts -notcontains $c)) {
        $env:PATH = "$c;$env:PATH"
        $PathParts = @($c) + $PathParts
        $AddedCuda += $c
    }
}

# 2. Detect RAM and NVIDIA GPU for safe hardware defaults
$TotalRamGiB = 0
try {
    $cs = Get-CimInstance -ClassName Win32_ComputerSystem -ErrorAction Stop
    $TotalRamGiB = [math]::Round($cs.TotalPhysicalMemory / 1GB)
} catch {
    $TotalRamGiB = 0
}

$GpuName = "NVIDIA Blackwell GPU"
$Nvidiasmi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
if ($Nvidiasmi) {
    try {
        $q = & $Nvidiasmi.Source --query-gpu=name --format=csv,noheader 2>$null | Select-Object -First 1
        if ($q) { $GpuName = $q.Trim() }
    } catch {}
}

$IsHighMem = ($TotalRamGiB -ge 96)
if ($IsHighMem) {
    if ($MaxContext -le 0) { $MaxContext = 262144 }
    if ($MaxRunning -le 0) { $MaxRunning = 8 }
    $PrefillChunk = 32768
    $VramReserveMiB = 4096
    $ConvCacheMiB = 24576
    $ConvCacheSlots = 32
    $ConvCacheMinFreeMiB = 4096
    $CheckpointPoolMiB = 6144
    if ([string]::IsNullOrEmpty($VisionMode)) { $VisionMode = "0" }
} else {
    if ($MaxContext -le 0) { $MaxContext = 65536 }
    if ($MaxRunning -le 0) { $MaxRunning = 4 }
    $PrefillChunk = 16384
    $VramReserveMiB = 1024
    $ConvCacheMiB = 4096
    $ConvCacheSlots = 16
    $ConvCacheMinFreeMiB = 2048
    $CheckpointPoolMiB = 2048
    if ([string]::IsNullOrEmpty($VisionMode)) { $VisionMode = "dynamic" }
}

# 3. Locate basalt.exe
$ResolvedBin = ""
$ResolvedDir = ""
if ($env:BASALT_BIN -and (Test-Path $env:BASALT_BIN)) {
    $ResolvedBin = (Resolve-Path $env:BASALT_BIN).Path
    $ResolvedDir = Split-Path -Parent (Split-Path -Parent $ResolvedBin)
} else {
    $SearchDirs = @()
    if ($BasaltDir) { $SearchDirs += $BasaltDir }
    $SearchDirs += @(
        (Join-Path $HOME "Projects\basalt"),
        (Join-Path $HOME "Projects\basalt_gx10"),
        (Join-Path $RepoDir "basalt"),
        (Join-Path $RepoDir "..\basalt")
    )
    foreach ($d in $SearchDirs) {
        $p1 = Join-Path $d "bin\basalt.exe"
        $p2 = Join-Path $d "build\bin\basalt.exe"
        $p3 = Join-Path $d "basalt.exe"
        if (Test-Path $p1) {
            $ResolvedBin = (Resolve-Path $p1).Path
            $ResolvedDir = (Resolve-Path $d).Path
            break
        } elseif (Test-Path $p2) {
            $ResolvedBin = (Resolve-Path $p2).Path
            $ResolvedDir = (Resolve-Path $d).Path
            break
        } elseif (Test-Path $p3) {
            $ResolvedBin = (Resolve-Path $p3).Path
            $ResolvedDir = (Resolve-Path $d).Path
            break
        }
    }
    if (-not $ResolvedBin) {
        $cmdExe = Get-Command basalt.exe -ErrorAction SilentlyContinue
        if ($cmdExe) {
            $ResolvedBin = $cmdExe.Source
            $ResolvedDir = Split-Path -Parent (Split-Path -Parent $ResolvedBin)
        }
    }
}

if (-not $ResolvedBin) {
    Write-Error @"
Could not find basalt.exe.

Install or build Basalt for Windows first:
  1. Download a Windows release archive (basalt-v*-windows-x64.zip / windows-arm64.zip) OR build from VS 2022 prompt:
       git clone https://github.com/Zerius486/basalt_gx10.git %USERPROFILE%\Projects\basalt
       cmake -S %USERPROFILE%\Projects\basalt -B %USERPROFILE%\Projects\basalt\build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp
       cmake --build %USERPROFILE%\Projects\basalt\build --target basalt basalt-bench basalt-vision
  2. Re-run .\start_windows.ps1 (or pass -BasaltDir C:\path\to\basalt).
"@
    exit 2
}

# Check optional FFmpeg shared DLLs for video support
$BinFolder = Split-Path -Parent $ResolvedBin
$HasFfmpeg = $false
if (Get-ChildItem -Path $BinFolder -Filter "avformat-*.dll" -ErrorAction SilentlyContinue) {
    $HasFfmpeg = $true
} else {
    foreach ($pd in ($env:PATH -split ";")) {
        if ($pd -and (Test-Path $pd) -and (Get-ChildItem -Path $pd -Filter "avformat-*.dll" -ErrorAction SilentlyContinue)) {
            $HasFfmpeg = $true
            break
        }
    }
}

# 4. Ensure Basalt server Python .venv exists when requirements.txt is present
$ReqFile = Join-Path $ResolvedDir "requirements.txt"
$VenvPy = Join-Path $ResolvedDir ".venv\Scripts\python.exe"
if ((Test-Path $ReqFile) -and (-not (Test-Path $VenvPy))) {
    if ($DryRun) {
        Write-Host "[dry-run] Would create Python venv at $(Join-Path $ResolvedDir '.venv') from $ReqFile"
    } else {
        Write-Host "Initializing Basalt Python .venv at $(Join-Path $ResolvedDir '.venv')..."
        $VenvPath = Join-Path $ResolvedDir ".venv"
        $PyLauncher = Get-Command py.exe -ErrorAction SilentlyContinue
        if ($PyLauncher) {
            & $PyLauncher.Source -3.12 -m venv $VenvPath
        } else {
            & python.exe -m venv $VenvPath
        }
        & (Join-Path $VenvPath "Scripts\pip.exe") install --upgrade pip -q
        & (Join-Path $VenvPath "Scripts\pip.exe") install -r $ReqFile
    }
}

# 5. Locate .basalt model pack
if (-not $Model) {
    $PackName = if ($Profile -eq "mix8") { "Qwen4-35B-A3B-MIX8-32-HCFP8.basalt" } else { "Qwen4-35B-A3B-Q8_0-HCFP8.basalt" }
    $ModelCandidates = @(
        (Join-Path $HOME "models\qwen4_35b_a3b\$PackName"),
        (Join-Path $RepoDir "models\$PackName")
    )
    foreach ($mc in $ModelCandidates) {
        if (Test-Path $mc) {
            $Model = (Resolve-Path $mc).Path
            break
        }
    }
}

if ((-not $Model) -or (-not (Test-Path $Model))) {
    Write-Error @"
Could not find Qwen4-35B-A3B ($Profile) .basalt pack.

Expected one of:
  $HOME\models\qwen4_35b_a3b\Qwen4-35B-A3B-MIX8-32-HCFP8.basalt
  $HOME\models\qwen4_35b_a3b\Qwen4-35B-A3B-Q8_0-HCFP8.basalt

Convert weights first or pass -Model C:\path\to\model.basalt.
"@
    exit 2
}

# 6. API key setup
$ApiKeyFile = Join-Path $HOME ".basalt_api_key"
if ((-not $NoAuth) -and (-not (Test-Path $ApiKeyFile))) {
    if ($DryRun) {
        Write-Host "[dry-run] Would generate API key at $ApiKeyFile"
    } else {
        $Bytes = New-Object byte[] 24
        $Rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
        $Rng.GetBytes($Bytes)
        $Token = [Convert]::ToBase64String($Bytes).Replace("+", "-").Replace("/", "_").TrimEnd("=")
        Set-Content -Path $ApiKeyFile -Value "sk-basalt-$Token" -Encoding Ascii -NoNewline
        Write-Host "Generated local API key at $ApiKeyFile"
    }
}

# 7. Assemble basalt.exe serve arguments
$ServeArgs = @(
    "serve",
    "--model", $Model,
    "--alias", "Qwen4-35B-A3B-FP8",
    "--host", $HostAddr,
    "--port", "$Port",
    "--max-running", "$MaxRunning",
    "--stall-seconds", "180",
    "--drafter", "dflash2",
    "--kv", "int8",
    "--ple-io", "ram",
    "--max-context", "$MaxContext",
    "--vram-reserve-mib", "$VramReserveMiB",
    "--mmap-experts",
    "--prefill", "$PrefillChunk",
    "--prompt-cache", "16",
    "--prompt-cache-every", "4096",
    "--checkpoint-pool-mib", "$CheckpointPoolMiB",
    "--conversation-cache-mib", "$ConvCacheMiB",
    "--conversation-cache-slots", "$ConvCacheSlots",
    "--conversation-cache-eviction", "value",
    "--conversation-cache-min-free-mib", "$ConvCacheMinFreeMiB",
    "--thinking-max-codeblocks", "6",
    "--thinking-loop-tokens", "128",
    "--force-call-on-reopen",
    "--exp", "q8_tile_min=256",
    "--cors-origin", "*"
)

if ($VisionMode -and ($VisionMode -ne "off")) {
    $ServeArgs += @("--vision", $VisionMode, "--media-cache")
}
if ((-not $NoAuth) -and (Test-Path $ApiKeyFile)) {
    $ServeArgs += @("--api-key-file", $ApiKeyFile)
}
if ($AllowedHosts) {
    foreach ($h in ($AllowedHosts -split ",")) {
        $trimmed = $h.Trim()
        if ($trimmed) {
            $ServeArgs += @("--allowed-host", $trimmed)
        }
    }
}

$DisplayHost = if ($HostAddr -eq "0.0.0.0") { "127.0.0.1" } else { $HostAddr }

Write-Host "========================================================================"
Write-Host "  Qwen4-35B-A3B One-Click Launcher (Windows / Basalt SM12x)"
Write-Host "------------------------------------------------------------------------"
Write-Host "  Hardware      : $GpuName | ${TotalRamGiB} GiB RAM"
if ($AddedCuda.Count -gt 0) {
    Write-Host "  CUDA PATH +   : $($AddedCuda -join '; ')"
}
Write-Host "  Engine        : $ResolvedBin"
Write-Host "  Model Pack    : $Model ($Profile)"
Write-Host "  Context/Slots : $MaxContext ctx x $MaxRunning slots | KV=int8 | Vision=$VisionMode"
Write-Host "  Video FFmpeg  : $(if ($HasFfmpeg) { 'Detected shared DLLs' } else { 'Not found on PATH (video off; text+image OK)' })"
Write-Host "  Endpoint      : http://${DisplayHost}:${Port}/v1  (model: Qwen4-35B-A3B-FP8)"
Write-Host "  Auth          : $(if ($NoAuth) { 'DISABLED (-NoAuth)' } else { $ApiKeyFile })"
Write-Host "========================================================================"

if ($DryRun) {
    $Formatted = ($ServeArgs | ForEach-Object { if ($_ -match "\s") { "`"$_`"" } else { $_ } }) -join " "
    Write-Host "Command (dry-run):"
    Write-Host "& `"$ResolvedBin`" $Formatted"
    exit 0
}

& $ResolvedBin @ServeArgs
exit $LASTEXITCODE
