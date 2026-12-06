# fetch-cuda.ps1 - Download the parts of the CUDA toolkit that the CUDA build
# needs (package.ps1 -Cuda) and lay them out as one toolkit folder.
#
# It uses NVIDIA's redistributable archives instead of the CUDA installer: no
# administrator rights, no installer, and every archive is checked against
# NVIDIA's manifest, whose own SHA-256 is pinned here.
#
# The build needs nvcc (with its crt headers and libnvvm) to compile candle's
# kernels to PTX, and cudarc runs `nvcc --version` to select its bindings.
# Nothing links against CUDA: cudarc loads the DLLs at run time. package.ps1
# bundles cublas, cublasLt, cudart, curand and nvrtc from this folder.
#
# Usage:
#   .\fetch-cuda.ps1                      # into vendor\cuda\v13.1
#   .\fetch-cuda.ps1 -Dest D:\cuda\v13.1  # somewhere else
#   .\fetch-cuda.ps1 -Force               # download and extract again
#
# Afterwards CUDA_PATH points at the folder and its bin is first on PATH, for
# this shell and, on GitHub Actions, for the later steps of the job. Keep the
# folder name vX.Y: package.ps1 reads the CUDA major version from CUDA_PATH.
# Keep this file ASCII only: PowerShell 5.1 misreads UTF-8 without a BOM.

param(
    [string]$Dest,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$Version        = "13.1.0"
$ManifestSha256 = "55304D9D831BB095D9594AAB276F96D2F0E30919F4CC1B3F6CA78CDB5F643E11"
$BaseUrl        = "https://developer.download.nvidia.com/compute/cuda/redist"
$Components     = @(
    "cuda_nvcc",     # nvcc, ptxas
    "cuda_crt",      # host/device runtime headers nvcc includes
    "libnvvm",       # cicc, the device compiler nvcc calls
    "cuda_cudart",   # cuda_runtime.h, cudart64_*.dll
    "cuda_cccl",     # libcu++ headers that the CUDA 13 headers include
    "cuda_nvrtc",    # nvrtc64_*.dll
    "libcublas",     # cublas64_*.dll, cublasLt64_*.dll
    "libcurand"      # curand64_*.dll
)

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$MajorMinor  = ($Version -split '\.')[0..1] -join '.'
if (-not $Dest) { $Dest = Join-Path $ProjectRoot "vendor\cuda\v$MajorMinor" }
$Stamp = Join-Path $Dest "voclaude-cuda-$Version.txt"

function Export-Cuda {
    $env:CUDA_PATH = $Dest
    $env:PATH = "$Dest\bin;$env:PATH"
    if ($env:GITHUB_ENV)  { "CUDA_PATH=$Dest" | Out-File -FilePath $env:GITHUB_ENV  -Append -Encoding utf8 }
    if ($env:GITHUB_PATH) { "$Dest\bin"      | Out-File -FilePath $env:GITHUB_PATH -Append -Encoding utf8 }
}

if ((Test-Path $Stamp) -and -not $Force) {
    Write-Host "CUDA $Version already at $Dest (use -Force to redo)" -ForegroundColor DarkGray
    Export-Cuda
    exit 0
}

$Tmp = Join-Path ([IO.Path]::GetTempPath()) "voclaude-cuda-$Version"
New-Item -ItemType Directory -Force $Tmp | Out-Null

function Get-Verified([string]$Url, [string]$File, [string]$Sha256) {
    if ((Test-Path $File) -and (Get-FileHash $File -Algorithm SHA256).Hash -eq $Sha256) { return }
    Write-Host "Downloading $Url" -ForegroundColor Cyan
    & curl.exe -fsSL --retry 3 -o $File $Url
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $Url" }
    if ((Get-FileHash $File -Algorithm SHA256).Hash -ne $Sha256) {
        Remove-Item $File
        throw "Checksum mismatch for $(Split-Path -Leaf $File)"
    }
}

$ManifestFile = Join-Path $Tmp "redistrib_$Version.json"
Get-Verified "$BaseUrl/redistrib_$Version.json" $ManifestFile $ManifestSha256
$Manifest = Get-Content $ManifestFile -Raw | ConvertFrom-Json

if (Test-Path $Dest) { Remove-Item -Recurse -Force $Dest }
New-Item -ItemType Directory -Force $Dest | Out-Null

foreach ($Name in $Components) {
    $Entry = $Manifest.$Name.'windows-x86_64'
    if (-not $Entry) { throw "$Name has no windows-x86_64 archive in CUDA $Version" }
    $Zip = Join-Path $Tmp (Split-Path -Leaf $Entry.relative_path)
    Get-Verified "$BaseUrl/$($Entry.relative_path)" $Zip $Entry.sha256.ToUpper()
    # Each archive holds one top folder (bin, include, lib, ...): merge them all.
    & "$env:SystemRoot\System32\tar.exe" -xf $Zip --strip-components=1 -C $Dest
    if ($LASTEXITCODE -ne 0) { throw "tar failed on $Zip" }
    Write-Host "  $Name $($Manifest.$Name.version)" -ForegroundColor DarkGray
}

if (-not (Test-Path "$Dest\bin\nvcc.exe")) { throw "nvcc.exe missing in $Dest\bin" }
"CUDA $Version redistributables: $($Components -join ', ')" | Out-File -FilePath $Stamp -Encoding ascii
Export-Cuda
& "$Dest\bin\nvcc.exe" --version | Select-Object -Last 2
Write-Host "CUDA_PATH=$Dest" -ForegroundColor Green
