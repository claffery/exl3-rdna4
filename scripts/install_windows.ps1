<#
.SYNOPSIS
    One-command Windows 11 installer for exl3-rdna4 and patched ExLlamaV3 v1.7.1.

.DESCRIPTION
    Supports:
      - AMD Radeon RX 9070 XT (gfx1201, 16 GiB) via ROCm 10.0.0 / PyTorch 2.13.0+rocm10.0.0
      - NVIDIA GeForce RTX 4070 Ti (sm_89, 12 GiB) via CUDA 12.8 / PyTorch 2.11.0+cu128

    Creates a Python 3.12 virtual environment, installs the matching PyTorch runtime
    and all ExLlamaV3 v1.7.1 dependencies, installs a prebuilt Windows release wheel
    (or builds from source when -BuildFromSource is set or no matching wheel exists),
    installs exl3-rdna4 in editable mode, and verifies the environment.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1
    powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1 -Gpu 9070xt
    powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1 -Gpu 4070ti -BuildFromSource
#>
[CmdletBinding()]
param(
    [ValidateSet("auto", "9070xt", "4070ti")]
    [string]$Gpu = "auto",

    [string]$VenvDir = ".venv",

    [string]$ReleaseTag = "v0.1.0-win-rc1",

    [switch]$BuildFromSource,

    [switch]$SkipVerify
)

$ErrorActionPreference = "Stop"

function Write-Step {
    param([string]$Message)
    Write-Host "`n==> $Message" -ForegroundColor Cyan
}

function Invoke-Checked {
    param(
        [string]$FilePath,
        [string[]]$Arguments
    )
    Write-Host "    > $FilePath $($Arguments -join ' ')" -ForegroundColor DarkGray
    # PowerShell 5.1 turns benign native stderr (e.g. git clone, pip notices) into a
    # terminating NativeCommandError when $ErrorActionPreference is "Stop".
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $FilePath @Arguments
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($exitCode -ne 0) {
        throw "Command failed with exit code $exitCode`: $FilePath $($Arguments -join ' ')"
    }
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([System.IO.Path]::IsPathRooted($VenvDir)) {
    $ResolvedVenv = [System.IO.Path]::GetFullPath($VenvDir)
} else {
    $ResolvedVenv = [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $VenvDir))
}

# ---------------------------------------------------------------------------
# Step 1: Validate paths (no spaces) and locate Python 3.12 x64
# ---------------------------------------------------------------------------
Write-Step "Step 1/6: Checking paths and locating Python 3.12 x64"

if ($RepoRoot -match '\s') {
    throw "Repository path contains spaces: '$RepoRoot'. Ninja and HIPCC/CUDA toolchains on Windows do not reliably handle spaces in paths. Move the repository to a path without spaces (for example, C:\src\exl3-rdna4) and re-run."
}
if ($ResolvedVenv -match '\s') {
    throw "Virtual environment path contains spaces: '$ResolvedVenv'. Ninja and HIPCC/CUDA toolchains on Windows dislike spaces in venv paths. Pass -VenvDir with no spaces (for example, -VenvDir C:\venvs\exl3-rdna4) and re-run."
}

$PythonCmd = $null
$PythonBaseArgs = @()

$PyProbeCode = "import sys, struct; print(f'{sys.version_info.major}.{sys.version_info.minor}:{struct.calcsize(chr(80))*8}')"

if (Get-Command "py" -ErrorAction SilentlyContinue) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $pyCheck = & py -3.12 -c $PyProbeCode 2>$null
        $pyExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($pyExit -eq 0 -and $pyCheck -and $pyCheck.Trim() -eq "3.12:64") {
        $PythonCmd = "py"
        $PythonBaseArgs = @("-3.12")
    }
}

if (-not $PythonCmd -and (Get-Command "python" -ErrorAction SilentlyContinue)) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $pyCheck = & python -c $PyProbeCode 2>$null
        $pyExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($pyExit -eq 0 -and $pyCheck -and $pyCheck.Trim() -eq "3.12:64") {
        $PythonCmd = "python"
        $PythonBaseArgs = @()
    }
}

if (-not $PythonCmd) {
    throw "Python 3.12 (64-bit x64) was not found. Install Python 3.12 x64 from https://www.python.org/downloads/windows/ and ensure 'py -3.12' or 'python' is on PATH."
}

Write-Host "    Found Python 3.12 x64 via: $PythonCmd $($PythonBaseArgs -join ' ')"

# ---------------------------------------------------------------------------
# Step 2: Detect GPU target
# ---------------------------------------------------------------------------
Write-Step "Step 2/6: Detecting GPU target"

if ($Gpu -eq "auto") {
    $gpuNames = @()
    try {
        $gpuNames = @(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name)
    } catch {
        throw "Could not query Win32_VideoController ($($_.Exception.Message)). Re-run with -Gpu 9070xt or -Gpu 4070ti."
    }

    Write-Host "    Detected video controller(s): $($gpuNames -join ', ')"
    $joinedNames = $gpuNames -join " | "
    if ($joinedNames -match "RX 9070|Radeon RX 90") {
        $Gpu = "9070xt"
    } elseif ($joinedNames -match "RTX 4070|NVIDIA") {
        $Gpu = "4070ti"
    } else {
        throw "Could not auto-detect an RX 9070 XT or RTX 4070 Ti from [$joinedNames]. Re-run with -Gpu 9070xt or -Gpu 4070ti."
    }
}

if ($Gpu -eq "9070xt") {
    $Backend = "rocm"
    $Arch = "gfx1201"
    $WheelPattern = "*rocm*gfx1201*win_amd64.whl"
    $RecommendedProfile = "balanced (or swarm6 for 6-stream 448K Q2)"
    Write-Host "    Target GPU: AMD Radeon RX 9070 XT ($Backend, $Arch, 16 GiB)"
} else {
    $Backend = "cuda"
    $Arch = "8.9"
    $WheelPattern = "*cu128*sm89*win_amd64.whl"
    $RecommendedProfile = "rtx4070ti-12g"
    Write-Host "    Target GPU: NVIDIA GeForce RTX 4070 Ti ($Backend, sm_89 / $Arch, 12 GiB)"
}

# ---------------------------------------------------------------------------
# Step 3: Create virtual environment and bootstrap build tools
# ---------------------------------------------------------------------------
Write-Step "Step 3/6: Creating virtual environment at $ResolvedVenv"

if (-not (Test-Path (Join-Path $ResolvedVenv "Scripts\python.exe"))) {
    $venvArgs = @($PythonBaseArgs + @("-m", "venv", $ResolvedVenv))
    Invoke-Checked -FilePath $PythonCmd -Arguments $venvArgs
} else {
    Write-Host "    Reusing existing virtual environment."
}

$VenvPython = Join-Path $ResolvedVenv "Scripts\python.exe"
Invoke-Checked -FilePath $VenvPython -Arguments @("-m", "pip", "install", "--upgrade", "pip", "wheel", "setuptools", "packaging", "ninja")

# ---------------------------------------------------------------------------
# Step 4: Install matching PyTorch and all ExLlamaV3 v1.7.1 dependencies
# ---------------------------------------------------------------------------
Write-Step "Step 4/6: Installing PyTorch and ExLlamaV3 v1.7.1 dependencies for $Gpu"

$CommonDeps = @(
    "tokenizers>=0.21.1",
    "numpy>=2.1.0",
    "rich",
    "typing_extensions",
    "safetensors>=0.3.2",
    "ninja",
    "pillow",
    "pyyaml",
    "marisa_trie",
    "pydantic",
    "llguidance>=1.7.0"
)

if ($Gpu -eq "4070ti") {
    Invoke-Checked -FilePath $VenvPython -Arguments @(
        "-m", "pip", "install", "--no-cache-dir",
        "torch==2.11.0",
        "--index-url", "https://download.pytorch.org/whl/cu128"
    )
    $NvidiaDeps = $CommonDeps + @("triton-windows")
    Invoke-Checked -FilePath $VenvPython -Arguments (@("-m", "pip", "install", "--no-cache-dir") + $NvidiaDeps)
} else {
    Invoke-Checked -FilePath $VenvPython -Arguments @(
        "-m", "pip", "install", "--no-cache-dir",
        "--extra-index-url", "https://stable.repo.amd.com/rocm/whl-next/",
        "torch[device-gfx1201]==2.13.0+rocm10.0.0",
        "rocm[libraries,devel,device-gfx1201]==10.0.0"
    )
    Invoke-Checked -FilePath $VenvPython -Arguments @("-m", "rocm_sdk", "init")
    # Do NOT install CUDA-only PyPI triton-windows on ROCm to avoid conflicts.
    Invoke-Checked -FilePath $VenvPython -Arguments (@("-m", "pip", "install", "--no-cache-dir") + $CommonDeps)
}

# ---------------------------------------------------------------------------
# Step 5: Install patched exllamav3 (prebuilt release wheel or source build)
# ---------------------------------------------------------------------------
Write-Step "Step 5/6: Installing patched ExLlamaV3 v1.7.1 ($Backend / $Arch)"

$InstalledPrebuilt = $false
if (-not $BuildFromSource) {
    $ReleaseApi = "https://api.github.com/repos/claffery/exl3-rdna4/releases/tags/$ReleaseTag"
    Write-Host "    Checking GitHub release '$ReleaseTag' for wheel matching '$WheelPattern'..."
    try {
        $headers = @{ "User-Agent" = "exl3-rdna4-windows-installer" }
        $release = Invoke-RestMethod -Uri $ReleaseApi -Headers $headers -TimeoutSec 20
        $asset = $release.assets | Where-Object { $_.name -like $WheelPattern } | Select-Object -First 1
        if ($asset) {
            $tmpWheel = Join-Path $env:TEMP $asset.name
            Write-Host "    Downloading $($asset.name) -> $tmpWheel"
            Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $tmpWheel -UseBasicParsing
            Invoke-Checked -FilePath $VenvPython -Arguments @("-m", "pip", "install", "--no-deps", "--force-reinstall", $tmpWheel)
            $InstalledPrebuilt = $true
        } else {
            Write-Warning "No matching wheel asset ('$WheelPattern') found in release '$ReleaseTag'. Falling back to source build."
        }
    } catch {
        Write-Warning "Could not fetch release '$ReleaseTag' ($($_.Exception.Message)). Falling back to source build."
    }
}

if (-not $InstalledPrebuilt) {
    # Initialize VS 2022 Build Tools DevShell if available
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsPath = & $vswhere -latest -products * -version "[17.0,18.0)" -property installationPath 2>$null
        if ($vsPath) {
            $devShellDll = Join-Path $vsPath "Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
            if (Test-Path $devShellDll) {
                Write-Host "    Entering VS 2022 DevShell: $vsPath"
                Import-Module $devShellDll
                Enter-VsDevShell -VsInstallPath $vsPath -SkipAutomaticLocation -DevCmdArguments "-arch=x64 -host_arch=x64" | Out-Null
            } else {
                Write-Warning "VS 2022 found at '$vsPath' but DevShell DLL was missing; continuing with current environment."
            }
        } else {
            Write-Warning "VS 2022 Build Tools (17.x) not detected via vswhere.exe. Source compilation requires MSVC 2022 x64 tools."
        }
    } else {
        Write-Warning "vswhere.exe not found. If source compilation fails, install Visual Studio 2022 Build Tools with the C++ desktop workload."
    }

    Push-Location $RepoRoot
    try {
        $env:DISTUTILS_USE_SDK = "1"
        Invoke-Checked -FilePath $VenvPython -Arguments @(
            "scripts/apply_patches.py",
            "--dest", "third_party/exllamav3"
        )
        Invoke-Checked -FilePath $VenvPython -Arguments @(
            "scripts/build_engine.py",
            "--src", "third_party/exllamav3",
            "--backend", $Backend,
            "--arch", $Arch,
            "--install"
        )
    } finally {
        Pop-Location
    }
}

# ---------------------------------------------------------------------------
# Step 6: Install exl3-rdna4 editable package and verify installation
# ---------------------------------------------------------------------------
Write-Step "Step 6/6: Installing exl3-rdna4 and verifying runtime"

Push-Location $RepoRoot
try {
    Invoke-Checked -FilePath $VenvPython -Arguments @("-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", ".")
    if (-not $SkipVerify) {
        Invoke-Checked -FilePath $VenvPython -Arguments @("scripts/verify_install.py", "--check-gpu")
    } else {
        Write-Host "    Skipping verification (-SkipVerify)."
    }
} finally {
    Pop-Location
}

Write-Host "`nDone! exl3-rdna4 Windows RC install completed for $Gpu ($Backend / $Arch)." -ForegroundColor Green
Write-Host "Next steps:" -ForegroundColor Green
Write-Host "  1. Activate the environment (or call .\.venv\Scripts\exl3-ctl.exe directly if ExecutionPolicy blocks Activate.ps1):"
Write-Host "       $ResolvedVenv\Scripts\Activate.ps1"
Write-Host "       (To allow Activate.ps1 once: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned)"
Write-Host "  2. Recommended profile for this GPU:"
Write-Host "       $RecommendedProfile"
Write-Host "  3. Start/stop/inspect the built-in zero-extra-dep OpenAI server (exl3-rdna4-server, CLI-only by default):"
Write-Host "       exl3-ctl start --model-dir C:\models\YourModel --profile auto --port 8081"
Write-Host "       (Supports Qwen4 tool calling, reasoning, --vision-pinned, JSON schema grammar, streaming_load,"
Write-Host "        MoEExpertResidencyManager, gdn_restore, and AdaptiveSpeculativeController using Python stdlib.)"
Write-Host "       exl3-ctl chat    # built-in streaming terminal chat (no extra UI needed)"
Write-Host "       exl3-ctl status / exl3-ctl stop / exl3-ctl logs"
Write-Host "       exl3-ctl gui     # optional local web dashboard + browser chat box (http://127.0.0.1:5050)"
Write-Host "  4. Run CPU unit tests:"
Write-Host "       python -B -m unittest discover -s tests -p `"test_*.py`" -v"
Write-Host "  5. See docs/windows.md for caveats, source-build tips, and profile details."
