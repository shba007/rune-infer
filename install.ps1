# Rune Infer installer for Windows (PowerShell 5.1+ / 7+).
#
#   irm https://raw.githubusercontent.com/shba007/rune-infer/main/install.ps1 | iex
#
# Environment overrides:
#   RUNE_INSTALL_ROLE   both, master or worker (prompts when unset)
#   RUNE_SKIP_DEPENDENCIES  set to 1 when prerequisites are already provisioned
#   RUNE_VERSION      release tag to install (default: latest), e.g. v0.2.0
#   RUNE_INSTALL_DIR  where to put the binary (default: <user-home>\.rune)
#   RUNE_REPO         GitHub repo (default: shba007/rune-infer)
#   RUNE_BASE_URL     download base URL or local directory (mirrors / offline installs)
#   RUNE_SKIP_VERIFY  set to 1 to skip the SHA-256 check (not recommended)
#   RUNE_NO_MODIFY_PATH  set to 1 to leave your PATH untouched

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is ~10x faster without the progress bar
try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch {}

function Get-Setting($name, $default) {
    $v = [Environment]::GetEnvironmentVariable($name)
    if ([string]::IsNullOrWhiteSpace($v)) { $default } else { $v }
}

$repo = Get-Setting 'RUNE_REPO' 'shba007/rune-infer'
$version = Get-Setting 'RUNE_VERSION' 'latest'
$userHome = $env:USERPROFILE
if ([string]::IsNullOrWhiteSpace($userHome)) { $userHome = [Environment]::GetFolderPath('UserProfile') }
$installDir = Get-Setting 'RUNE_INSTALL_DIR' ''
if (-not $installDir) {
    if ([string]::IsNullOrWhiteSpace($userHome) -or -not [IO.Path]::IsPathRooted($userHome)) {
        throw 'Cannot resolve user home; set RUNE_INSTALL_DIR explicitly.'
    }
    $installDir = Join-Path $userHome '.rune'
}
$installDir = [IO.Path]::GetFullPath($installDir)

$roles = switch (Get-Setting 'RUNE_INSTALL_ROLE' '') {
    'both' { 'master'; 'worker' }
    'master' { 'master' }
    'worker' { 'worker' }
    '' {
        switch (Read-Host 'Install Rune Infer [1] both [2] master [3] worker') {
            '1' { 'master'; 'worker' }
            '2' { 'master' }
            '3' { 'worker' }
            default { throw 'Choose both, master or worker.' }
        }
    }
    default { throw 'RUNE_INSTALL_ROLE must be both, master or worker.' }
}


# Some Windows PowerShell setups return $null for the .NET type below, so fall back to the
# environment variables (PROCESSOR_ARCHITEW6432 is set when a 32-bit shell runs on 64-bit Windows).
$arch = $null
try { $arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture } catch {}
if (-not $arch) {
    $raw = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
    $arch = switch ($raw) { 'AMD64' { 'X64' } 'ARM64' { 'Arm64' } default { $raw } }
}
$arch = "$arch"
$forced = Get-Setting 'RUNE_PLATFORM' ''
if ($forced) { $arch = @{ 'windows-x64' = 'X64'; 'windows-arm64' = 'Arm64' }[$forced] }
switch ($arch) {
    'X64'   { $platform = 'windows-x64' }
    'Arm64' { $platform = 'windows-arm64' }
    default { throw "Unsupported CPU architecture '$arch'. Build from source: cargo install --git https://github.com/$repo" }
}

$base = Get-Setting 'RUNE_BASE_URL' ''
if ($base) { $base = $base.TrimEnd('/', '\') }
elseif ($version -eq 'latest') { $base = "https://github.com/$repo/releases/latest/download" }
else {
    if (-not $version.StartsWith('v')) { $version = "v$version" }
    $base = "https://github.com/$repo/releases/download/$version"
}

function Fetch($name, $dest) {
    if (Test-Path -LiteralPath $base -PathType Container) {
        $src = Join-Path $base $name
        if (-not (Test-Path -LiteralPath $src)) { throw "$src not found" }
        Copy-Item -LiteralPath $src -Destination $dest
    } else {
        try { Invoke-WebRequest -UseBasicParsing -Uri "$base/$name" -OutFile $dest }
        catch { throw "Download failed: $base/$name`n$($_.Exception.Message)" }
    }
}


function Assert-RegularFile($path) {
    $file = Get-Item -LiteralPath $path -Force
    if ($file.PSIsContainer -or ($file.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Expected a regular file at $path."
    }
}

function Get-BinaryVersion($path, $name) {
    Assert-RegularFile $path
    $reported = & $path --version
    if ($LASTEXITCODE -ne 0 -or $reported -notmatch ('^' + [Regex]::Escape($name) + ' [0-9]+\.[0-9]+\.[0-9]+')) {
        throw "Unrecognized $name executable at $path."
    }
    $reported
}

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("rune-infer-" + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tmp | Out-Null
$keepTemp = $false
try {

    $packages = @()
    New-Item -ItemType Directory -Force -Path $installDir | Out-Null
    foreach ($role in $roles) {
        $bin = "rune-infer-$role"
        $assetPlatform = $platform
        $archive = "$bin-$assetPlatform.zip"
        $zip = Join-Path $tmp $archive
        try { Fetch $archive $zip }
        catch {
            if ($assetPlatform -ne 'windows-arm64') { throw }
            Write-Warning "No Arm64 build for $bin; using Windows x64 emulation."
            $assetPlatform = 'windows-x64'
            $archive = "$bin-$assetPlatform.zip"
            $zip = Join-Path $tmp $archive
            Fetch $archive $zip
        }
        if ((Get-Setting 'RUNE_SKIP_VERIFY' '0') -eq '1') {
            Write-Warning "Skipping checksum verification for $archive."
        } else {
            Fetch "$archive.sha256" "$zip.sha256"
            $expected = ((Get-Content -LiteralPath "$zip.sha256" -Raw).Trim() -split '\s+')[0]
            $actual = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
            if ($expected -ne $actual) { throw "Checksum mismatch for $archive. Installation unchanged." }
        }
        $extract = Join-Path $tmp $role
        Expand-Archive -LiteralPath $zip -DestinationPath $extract
        $exe = Join-Path $extract "$bin.exe"
        $candidateVersion = Get-BinaryVersion $exe $bin
        if ($version -ne 'latest' -and $candidateVersion -ne "$bin $($version.TrimStart('v'))") {
            throw "Downloaded $bin does not match the requested version."
        }
        $target = Join-Path $installDir "$bin.exe"
        $backup = $null
        if (Test-Path -LiteralPath $target) {
            $null = Get-BinaryVersion $target $bin
            $backup = Join-Path $tmp "previous-$bin.exe"
            Copy-Item -LiteralPath $target -Destination $backup
        }
        $packages += @{ Source = $exe; Target = $target; Backup = $backup; Name = $bin; Version = $candidateVersion; Platform = $assetPlatform }
    }

    $legacy = Join-Path $installDir 'rune-infer.exe'
    $legacyBackup = Join-Path $installDir 'rune-infer.legacy.exe'
    $launcher = Join-Path $installDir 'rune-infer.cmd'
    $launcherExists = $false
    if ($roles -contains 'master') {
        $launcherExists = Test-Path -LiteralPath $launcher
        if ($launcherExists) {
            Assert-RegularFile $launcher
            if ((Get-Content -LiteralPath $launcher -TotalCount 2)[1] -ne 'REM Rune Infer master launcher') {
                throw 'Destination conflicts with an unrecognized rune-infer.cmd.'
            }
        }
        if (Test-Path -LiteralPath $legacy) {
            $null = Get-BinaryVersion $legacy 'rune-infer'
            if (Test-Path -LiteralPath $legacyBackup) { throw 'The legacy executable backup already exists.' }
        }
    }

    if ($roles -contains 'worker' -and (Get-Setting 'RUNE_SKIP_DEPENDENCIES' '0') -ne '1') {
        $dependencies = @()
        if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { $dependencies += 'Gyan.FFmpeg' }
        $worker = $packages | Where-Object { $_.Name -eq 'rune-infer-worker' }
        $cpu = $worker.Platform -replace '^windows-', ''
        $runtime = Get-ItemProperty -LiteralPath "HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\$cpu" -ErrorAction SilentlyContinue
        if ($runtime.Installed -ne 1) { $dependencies += "Microsoft.VCRedist.2015+.$cpu" }
        foreach ($dependency in $dependencies) {
            if (-not (Get-Command winget -ErrorAction SilentlyContinue)) { throw "Install $dependency or use Windows Package Manager before retrying." }
            & winget install --id $dependency --exact --accept-package-agreements --accept-source-agreements
            if ($LASTEXITCODE -ne 0) { throw "Could not install $dependency." }
        }
    }

    $written = @()
    $legacyMoved = $false
    $launcherCreated = $false
    try {
        foreach ($package in $packages) {
            $written += $package
            Copy-Item -LiteralPath $package.Source -Destination $package.Target -Force
            if ((Get-BinaryVersion $package.Target $package.Name) -ne $package.Version) { throw 'Installed executable validation failed.' }
            if ($package.Name -eq 'rune-infer-worker' -and -not $env:RUNE_HOME) {
                Push-Location -LiteralPath $tmp
                try { & $package.Target setup } finally { Pop-Location }
            } else {
                & $package.Target setup
            }
            if ($LASTEXITCODE -ne 0) { throw "Could not configure $($package.Name)." }
        }
        if ($roles -contains 'master') {
            if (Test-Path -LiteralPath $legacy) {
                Move-Item -LiteralPath $legacy -Destination $legacyBackup
                $legacyMoved = $true
            }
            if (-not $launcherExists) {
                $launcherCreated = $true
                Set-Content -LiteralPath $launcher -Encoding Ascii -Value @('@echo off', 'REM Rune Infer master launcher', '"%~dp0rune-infer-master.exe" %*')
            }
        }
    } catch {
        try {
            if ($launcherCreated -and (Test-Path -LiteralPath $launcher)) { Remove-Item -LiteralPath $launcher -Force }
            if ($legacyMoved) { Move-Item -LiteralPath $legacyBackup -Destination $legacy }
            foreach ($package in $written) {
                if ($package.Backup) { Copy-Item -LiteralPath $package.Backup -Destination $package.Target -Force }
                elseif (Test-Path -LiteralPath $package.Target) { Remove-Item -LiteralPath $package.Target -Force }
            }
        } catch {
            $keepTemp = $true
            throw "Could not restore the previous executables. Backups retained in $tmp."
        }
        throw
    }
    foreach ($package in $packages) { Write-Host "Installed: $($package.Target) ($($package.Version))" }

    # Add to the *user* PATH (no admin needed) and to this session.
    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    function Normalize-PathEntry($entry) {
        try { [IO.Path]::GetFullPath([Environment]::ExpandEnvironmentVariables($entry.Trim('"'))).TrimEnd('\', '/') }
        catch { $entry }
    }
    $entries = @($userPath -split ';' | Where-Object { $_ })
    $normalized = @($entries | ForEach-Object { Normalize-PathEntry $_ })
    $wanted = Normalize-PathEntry $installDir
    if ((Get-Setting 'RUNE_NO_MODIFY_PATH' '0') -eq '1') {
        Write-Host "Skipped PATH update. Add $installDir to your PATH manually."
    } else {
        if ($normalized -notcontains $wanted) {
            [Environment]::SetEnvironmentVariable('Path', ((@($installDir) + $entries) -join ';'), 'User')
        }
        $sessionEntries = @($env:Path -split ';' | Where-Object { $_ } | ForEach-Object { Normalize-PathEntry $_ })
        if ($sessionEntries -notcontains $wanted) { $env:Path = "$installDir;$env:Path" }
        Write-Host 'User PATH configured (open a new terminal for other windows).'
    }

    if ($roles -contains 'master') { Write-Host "Start the dashboard with 'rune-infer serve'." }
    if ($roles -contains 'worker') { Write-Host "Start the worker with 'rune-infer-worker serve'." }
}
catch {
    # iex hides where an error came from, so surface the message and the line.
    throw ("{0}`n  at {1}" -f $_.Exception.Message, $_.InvocationInfo.PositionMessage.Trim())
}
finally {
    $resolvedTemp = [IO.Path]::GetFullPath($tmp)
    $tempParent = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\') + '\'
    if (-not $keepTemp -and $resolvedTemp.StartsWith($tempParent, [StringComparison]::OrdinalIgnoreCase) -and [IO.Path]::GetFileName($resolvedTemp).StartsWith('rune-infer-')) {
        Remove-Item -LiteralPath $resolvedTemp -Recurse -Force -ErrorAction SilentlyContinue
    }
}
