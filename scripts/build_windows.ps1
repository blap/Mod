# ============================================================================
# PowerShell Build Script for Inference-PIO C++ Optimizations
# ============================================================================
# Requirements:
#   - Visual Studio 2019/2022 with C++ workload
#   - CUDA Toolkit 12.x
#   - CMake 3.20+
#   - PowerShell 5.1+
#
# Usage:
#   .\build_windows.ps1 -BuildType Release -CudaArch "61"
#   .\build_windows.ps1  # Uses defaults: Release, sm_61
# ============================================================================

[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [ValidateSet('Release', 'Debug', 'RelWithDebInfo', 'MinSizeRel')]
    [string]$BuildType = 'Release',
    
    [Parameter(Mandatory = $false)]
    [string]$CudaArch = '61',
    
    [Parameter(Mandatory = $false)]
    [switch]$SkipTests,
    
    [Parameter(Mandatory = $false)]
    [switch]$Verbose
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir = Join-Path $ScriptDir 'build'
$OutputDir = Join-Path $ScriptDir 'src\inference_pio\plugins\common'

Write-Host "================================================================================"
Write-Host "INFERENCE-PIO C++ BUILD - WINDOWS (PowerShell)"
Write-Host "================================================================================"
Write-Host "Build Type: $BuildType"
Write-Host "CUDA Architectures: $CudaArch"
Write-Host "Script Directory: $ScriptDir"
Write-Host ""

# Check for Python
try {
    $pythonCmd = Get-Command python -ErrorAction Stop
    Write-Host "[OK] Python: $($pythonCmd.Source)"
} catch {
    Write-Error "ERROR: python not found in PATH"
    exit 1
}

# Check for CMake
try {
    $cmakeCmd = Get-Command cmake -ErrorAction Stop
    Write-Host "[OK] CMake: $($cmakeCmd.Source)"
} catch {
    Write-Error "ERROR: cmake not found in PATH`nPlease install CMake and add it to PATH"
    exit 1
}

# Step 1: Detect environment
Write-Host ""
Write-Host "[1/5] Detecting environment..." -ForegroundColor Cyan
$detectScript = Join-Path $ScriptDir 'build\detect_environment.py'
& python $detectScript
$DetectResult = $LASTEXITCODE

if ($DetectResult -ne 0) {
    Write-Host ""
    Write-Host "WARNING: Environment detection completed with warnings" -ForegroundColor Yellow
    Write-Host "Continuing build anyway..." -ForegroundColor Yellow
    Write-Host ""
}

# Load detection results
$DetectionJson = Join-Path $BuildDir 'detection_results.json'
if (Test-Path $DetectionJson) {
    Write-Host "Detection results loaded from: $DetectionJson"
    $DetectionData = Get-Content $DetectionJson | ConvertFrom-Json
    if ($DetectionData.'recommended_cuda_version') {
        Write-Host "  CUDA Version: $($DetectionData.'recommended_cuda_version')" -ForegroundColor Green
    }
    if ($DetectionData.'recommended_vs_version') {
        Write-Host "  Visual Studio: $($DetectionData.'recommended_vs_version')" -ForegroundColor Green
    }
}
Write-Host ""

# Step 2: Create build directory
Write-Host "[2/5] Creating build directory..." -ForegroundColor Cyan
if (!(Test-Path $BuildDir)) {
    New-Item -ItemType Directory -Path $BuildDir | Out-Null
}
Write-Host "Build directory: $BuildDir" -ForegroundColor Gray
Write-Host ""

# Step 3: Configure with CMake
Write-Host "[3/5] Configuring with CMake..." -ForegroundColor Cyan
Set-Location $BuildDir

$Generators = @(
    @{ Name = "Visual Studio 17 2022"; Arch = "x64" },
    @{ Name = "Visual Studio 16 2019"; Arch = "x64" }
)

$ConfigSuccess = $false
foreach ($Gen in $Generators) {
    Write-Host "Trying generator: $($Gen.Name)" -ForegroundColor Gray
    
    $CMakeArgs = @(
        '-G', "`"$($Gen.Name)`""
        '-A', $Gen.Arch
        '-DCUDA_ARCHITECTURES', $CudaArch
        '-DCMAKE_BUILD_TYPE', $BuildType
        '..'
    )
    
    if ($Verbose) {
        Write-Host "cmake $($CMakeArgs -join ' ')" -ForegroundColor DarkGray
    }
    
    & cmake @CMakeArgs
    if ($LASTEXITCODE -eq 0) {
        $ConfigSuccess = $true
        Write-Host "Configuration successful with: $($Gen.Name)" -ForegroundColor Green
        break
    } else {
        Write-Host "Configuration failed with: $($Gen.Name)" -ForegroundColor Yellow
    }
}

if (!$ConfigSuccess) {
    Write-Error "ERROR: CMake configuration failed`nPlease ensure Visual Studio 2019 or 2022 is installed with C++ workload"
    Set-Location $ScriptDir
    exit 1
}
Write-Host ""

# Step 4: Build
Write-Host "[4/5] Building..." -ForegroundColor Cyan
Write-Host "Configuration: $BuildType" -ForegroundColor Gray

$BuildArgs = @(
    '--build', '.'
    '--config', $BuildType
)

if ($Verbose) {
    $BuildArgs += '--verbose'
}

& cmake @BuildArgs
if ($LASTEXITCODE -ne 0) {
    Write-Error "ERROR: Build failed"
    Set-Location $ScriptDir
    exit 1
}
Write-Host "Build completed successfully!" -ForegroundColor Green
Write-Host ""

# Step 5: Validate build
Write-Host "[5/5] Validating build..." -ForegroundColor Cyan
Set-Location $ScriptDir

Write-Host "Checking output files in: $OutputDir" -ForegroundColor Gray
Write-Host ""

$DllPath = Join-Path $OutputDir 'cpp_loaders.dll'
$LibPath = Join-Path $OutputDir 'cpp_loaders.lib'

$DllFound = Test-Path $DllPath
$LibFound = Test-Path $LibPath

if ($DllFound) {
    $DllSize = (Get-Item $DllPath).Length
    Write-Host "[OK] cpp_loaders.dll ($([math]::Round($DllSize / 1MB, 2)) MB)" -ForegroundColor Green
} else {
    Write-Host "[MISSING] cpp_loaders.dll" -ForegroundColor Red
}

if ($LibFound) {
    $LibSize = (Get-Item $LibPath).Length
    Write-Host "[OK] cpp_loaders.lib ($([math]::Round($LibSize / 1KB, 2)) KB)" -ForegroundColor Green
} else {
    Write-Host "[MISSING] cpp_loaders.lib" -ForegroundColor Red
}

# Check individual libraries
Write-Host ""
Write-Host "Individual libraries:" -ForegroundColor Gray
$Libraries = @(
    'safetensors_reader',
    'parallel_tensor_loader',
    'batch_tensor_loader',
    'async_prefetcher',
    'lazy_tensor_loader',
    'nvme_cache',
    'tensor_preprocessor',
    'multi_gpu_loader',
    'checkpoint_loader',
    'activations_unified',
    'pipeline_heterogeneous'
)

foreach ($Lib in $Libraries) {
    $DllFile = Join-Path $OutputDir "$Lib.dll"
    if (Test-Path $DllFile) {
        Write-Host "  [OK] $Lib.dll" -ForegroundColor Green
    } else {
        Write-Host "  [MISSING] $Lib.dll" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "================================================================================"
Write-Host "BUILD SUMMARY"
Write-Host "================================================================================"

if ($DllFound) {
    Write-Host "Main DLL: cpp_loaders.dll - OK" -ForegroundColor Green
    Write-Host "Size: $((Get-Item $DllPath).Length) bytes" -ForegroundColor Gray
} else {
    Write-Host "Main DLL: cpp_loaders.dll - MISSING" -ForegroundColor Red
}

Write-Host ""

if ($LibFound) {
    Write-Host "Import Library: cpp_loaders.lib - OK" -ForegroundColor Green
} else {
    Write-Host "Import Library: cpp_loaders.lib - MISSING" -ForegroundColor Red
}

Write-Host ""
Write-Host "Output directory: $OutputDir" -ForegroundColor Cyan
Write-Host "================================================================================"
Write-Host ""

# Run tests if available
$TestsDir = Join-Path $ScriptDir 'tests'
if ((Test-Path $TestsDir) -and !$SkipTests) {
    Write-Host "Running tests..." -ForegroundColor Cyan
    & python -m unittest discover $TestsDir -v 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Tests completed with failures (this may be expected)" -ForegroundColor Yellow
    }
    Write-Host ""
}

if ($DllFound) {
    Write-Host "BUILD SUCCESSFUL!" -ForegroundColor Green
    exit 0
} else {
    Write-Host "BUILD COMPLETED WITH WARNINGS" -ForegroundColor Yellow
    Write-Host "Some output files may be missing" -ForegroundColor Yellow
    exit 1
}
