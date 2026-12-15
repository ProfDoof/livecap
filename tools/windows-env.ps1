# Prepares this PowerShell session for building livecap on Windows: it sets
# environment variables, which outlast the script. Run it, then build as usual:
#
#   tools\windows-env.ps1
#   cargo build --release
#
# Why each setting is needed:
# - Visual Studio's developer environment: Ninja needs cl.exe on PATH.
# - CMAKE_GENERATOR=Ninja: with the Visual Studio generator, MSBuild runs
#   llama.cpp's vulkan-shaders-gen sub-build out of order and fails.
# - CMAKE_TOOLCHAIN_FILE: builds every C++ library with the static C runtime,
#   as CTranslate2 requires (see tools\windows-static-crt.cmake).
# - CARGO_TARGET_DIR: a short path. Deep build folders pass MAX_PATH, which
#   cl.exe does not support even with long paths enabled.
# - VULKAN_SDK and nuget.exe: llama.cpp's Vulkan backend, and the MKL download.

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Visual Studio with the "Desktop development with C++" workload is not installed.' }
& "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation | Out-Null

if (-not $env:VULKAN_SDK) {
    $env:VULKAN_SDK = [Environment]::GetEnvironmentVariable('VULKAN_SDK', 'Machine')
}
if (-not $env:VULKAN_SDK) { throw 'The Vulkan SDK is not installed (VULKAN_SDK is not set).' }
$env:PATH = "$env:VULKAN_SDK\Bin;$env:PATH"

if (-not (Get-Command nuget.exe -ErrorAction SilentlyContinue)) {
    $nuget = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\Microsoft.NuGet_*\nuget.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $nuget) { throw 'nuget.exe was not found; install it with: winget install Microsoft.NuGet' }
    $env:PATH = "$($nuget.DirectoryName);$env:PATH"
}

$env:CMAKE_GENERATOR = 'Ninja'
$env:CMAKE_TOOLCHAIN_FILE = "$repo\tools\windows-static-crt.cmake" -replace '\\', '/'
if (-not $env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR = 'C:\lc' }
Write-Host "Ready to build livecap; output goes to $env:CARGO_TARGET_DIR"
