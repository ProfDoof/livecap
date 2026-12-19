# Installs the scanners in tools\checkers.txt, at their versions, on Windows
# (macOS, Linux: tools/install-checkers.sh). Tools already at the right
# version are left alone. Needs Rust (cargo).
#
#   tools\install-checkers.ps1

$ErrorActionPreference = 'Stop'
$list = Join-Path $PSScriptRoot 'checkers.txt'
$bin = Join-Path $(if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $HOME '.cargo' }) 'bin'
New-Item -ItemType Directory -Force $bin | Out-Null

function Get-CheckerVersion($tool) {
    $out = try {
        switch ($tool) {
            'gitleaks' { & gitleaks version 2>$null }
            'cargo-machete' { & cargo machete --version 2>$null }
            default { & $tool --version 2>$null }
        }
    } catch { $null }
    if ("$out" -match '\d+\.\d+\.\d+') { $Matches[0] }
}

$lines = Get-Content $list | Where-Object { $_ -notmatch '^\s*(#|$)' } | ForEach-Object { , ($_ -split '\s+') }
foreach ($f in $lines | Where-Object { $_[0] -ne 'sha256' }) {
    $tool, $version, $from, $crate = $f
    if ((Get-CheckerVersion $tool) -eq $version) { "${tool} ${version}: installed"; continue }
    "${tool} ${version}: installing"
    if ($from -eq 'cargo') {
        cargo install --locked --force "$crate@$version"
        if ($LASTEXITCODE -ne 0) { throw "cargo install $crate failed" }
    } else {
        $platform = 'windows_x64.zip'
        $sha = ($lines | Where-Object { $_[0] -eq 'sha256' -and $_[1] -eq $platform })[2]
        $tmp = Join-Path ([IO.Path]::GetTempPath()) ([IO.Path]::GetRandomFileName())
        New-Item -ItemType Directory $tmp | Out-Null
        $archive = Join-Path $tmp "gitleaks_${version}_$platform"
        Invoke-WebRequest -UseBasicParsing -OutFile $archive "https://github.com/gitleaks/gitleaks/releases/download/v$version/gitleaks_${version}_$platform"
        $got = (Get-FileHash -Algorithm SHA256 $archive).Hash
        if ($got -ne $sha) { Remove-Item -Recurse $tmp; throw "gitleaks archive: SHA-256 $got, expected $sha" }
        Expand-Archive $archive -DestinationPath $tmp
        Move-Item -Force (Join-Path $tmp 'gitleaks.exe') (Join-Path $bin 'gitleaks.exe')
        Remove-Item -Recurse $tmp
    }
    if ((Get-CheckerVersion $tool) -ne $version) {
        throw "${tool}: installed, but the one on PATH ($((Get-Command $tool -ErrorAction SilentlyContinue).Source)) is not $version"
    }
}
