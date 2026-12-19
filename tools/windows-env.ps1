# Prepares this PowerShell session for building livecap on Windows: it sets
# environment variables, which outlast the script. Run it, then build as usual:
#
#   tools\windows-env.ps1
#   cargo build --release
#
# Why each setting is needed:
# - CARGO_TARGET_DIR, a short folder (C:\lc unless already set): build
#   folders nest deeply, and cl.exe fails on paths over 260 characters even
#   with long paths enabled. A subst drive does not help, because Cargo
#   resolves it back to the long path. The repository's target\ becomes a
#   junction to that folder, so the packager, which looks in
#   target\release, finds the DLLs sherpa-onnx copies there.
# - Visual Studio's developer environment: Ninja needs cl.exe on PATH.
# - CMAKE_GENERATOR=Ninja: with the Visual Studio generator, MSBuild runs
#   llama.cpp's vulkan-shaders-gen sub-build out of order and fails.
# - CMAKE_TOOLCHAIN_FILE: builds every C++ library with the static C runtime,
#   as CTranslate2 requires (see tools\windows-static-crt.cmake).
# - VULKAN_SDK and nuget.exe: llama.cpp's Vulkan backend, and the MKL download.
# - The prebuilt sherpa-onnx archive: checked against
#   tools\sherpa-onnx-archives.txt and put in .sherpa-onnx\, where
#   .cargo\config.toml points sherpa-onnx's build script (see
#   tools\sherpa-onnx-archives.sh, which does the same on macOS).

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Split-Path -Parent $PSScriptRoot)).Path

if (-not $env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR = 'C:\lc' }
New-Item -ItemType Directory -Force $env:CARGO_TARGET_DIR | Out-Null
$target = Join-Path $repo 'target'
$link = Get-Item $target -Force -ErrorAction SilentlyContinue
if (-not $link) {
    New-Item -ItemType Junction -Path $target -Target $env:CARGO_TARGET_DIR | Out-Null
} elseif ($link.LinkType -ne 'Junction') {
    throw "$target is a folder, not a junction to $env:CARGO_TARGET_DIR. Delete it and run this again."
} elseif ((Resolve-Path $link.Target[0]).Path -ne (Resolve-Path $env:CARGO_TARGET_DIR).Path) {
    throw "$target points to $($link.Target), not $env:CARGO_TARGET_DIR. Delete the junction and run this again."
}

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

# The prebuilt sherpa-onnx archive, checked (see tools\sherpa-onnx-archives.sh).
$line = Get-Content "$repo\tools\sherpa-onnx-archives.txt" | Where-Object { $_ -notmatch '^#' -and $_ -match 'win-x64-shared-MT-Release-lib' }
if (-not $line) { throw 'tools\sherpa-onnx-archives.txt has no win-x64 archive' }
$sha, $name = -split $line
$version = ($name -replace '^sherpa-onnx-v', '') -replace '-.*$', ''
function Get-Sha256($path) { (Get-FileHash -Algorithm SHA256 $path).Hash.ToLower() }
$checked = Join-Path $repo '.sherpa-onnx'
New-Item -ItemType Directory -Force $checked | Out-Null
$archive = Join-Path $checked $name
if (-not (Test-Path $archive) -or (Get-Sha256 $archive) -ne $sha) {
    Remove-Item -Force $archive -ErrorAction SilentlyContinue
    Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/k2-fsa/sherpa-onnx/releases/download/v$version/$name" -OutFile "$archive.part"
    $got = Get-Sha256 "$archive.part"
    if ($got -ne $sha) {
        Remove-Item -Force "$archive.part"
        throw "$name has SHA-256 $got, expected $sha; not used"
    }
    Move-Item -Force "$archive.part" $archive
}
# The build script uses its cache first: delete what this check did not put there.
$cache = Join-Path $env:CARGO_TARGET_DIR 'sherpa-onnx-prebuilt'
$cached = Join-Path $cache $name
$unpacked = Join-Path $cache ($name -replace '\.tar\.bz2$', '')
if ((Test-Path $cached) -and (Get-Sha256 $cached) -ne $sha) {
    Write-Host "Deleting the build's cached $name, which does not match"
    Remove-Item -Recurse -Force $cached, $unpacked -ErrorAction SilentlyContinue
} elseif (-not (Test-Path $cached) -and (Test-Path $unpacked)) {
    Write-Host 'Deleting libraries the build unpacked from an archive no longer there to check'
    Remove-Item -Recurse -Force $unpacked
}

$env:CMAKE_GENERATOR = 'Ninja'
$env:CMAKE_TOOLCHAIN_FILE = "$repo\tools\windows-static-crt.cmake" -replace '\\', '/'
Write-Host "Ready to build livecap; target\ is $env:CARGO_TARGET_DIR"
