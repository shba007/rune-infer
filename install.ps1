# Rune Infer installer for Windows (PowerShell 5.1+ / 7+).
#
#   irm https://raw.githubusercontent.com/shba007/rune-infer/main/install.ps1 | iex
#
# Environment overrides:
#   RUNE_INSTALL_ROLE   worker, the only role installed on a computer
#   RUNE_POOL_INVITE    one-time invitation (or set invite in config.json); RUNE_POOL_MASTER / RUNE_POOL_MODEL override config.json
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

if ((Get-Setting 'RUNE_INSTALL_ROLE' 'worker') -ne 'worker') {
    throw 'Only the worker is installed on a computer. Run the master from its container image.'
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
    New-Item -ItemType Directory -Force -Path $installDir | Out-Null
    $bin = 'rune-infer-worker'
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
    $extract = Join-Path $tmp 'worker'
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

    if ((Get-Setting 'RUNE_SKIP_DEPENDENCIES' '0') -ne '1') {
        $dependencies = @()
        if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { Write-Warning 'FFmpeg is not installed. Video input needs it.' }
        $cpu = $assetPlatform -replace '^windows-', ''
        $runtime = Get-ItemProperty -LiteralPath "HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\$cpu" -ErrorAction SilentlyContinue
        if ($runtime.Installed -ne 1) { $dependencies += "Microsoft.VCRedist.2015+.$cpu" }
        foreach ($dependency in $dependencies) {
            if (-not (Get-Command winget -ErrorAction SilentlyContinue)) { throw "Install $dependency or use Windows Package Manager before retrying." }
            & winget install --id $dependency --exact --accept-package-agreements --accept-source-agreements
            if ($LASTEXITCODE -ne 0) { throw "Could not install $dependency." }
        }
    }

    try {
        Copy-Item -LiteralPath $exe -Destination $target -Force
        if ((Get-BinaryVersion $target $bin) -ne $candidateVersion) { throw 'Installed executable validation failed.' }
        if ($env:RUNE_HOME) {
            & $target setup
        } else {
            Push-Location -LiteralPath $tmp
            try { & $target setup } finally { Pop-Location }
        }
        if ($LASTEXITCODE -ne 0) { throw "Could not configure $bin." }
    } catch {
        try {
            if ($backup) { Copy-Item -LiteralPath $backup -Destination $target -Force }
            elseif (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Force }
        } catch {
            $keepTemp = $true
            throw "Could not restore the previous executable. A backup is retained in $tmp."
        }
        throw
    }
    Write-Host "Installed: $target ($candidateVersion)"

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

    $master = Get-Setting 'RUNE_POOL_MASTER' ''
    $model = Get-Setting 'RUNE_POOL_MODEL' ''
    $configHome = if ($env:RUNE_HOME) { $env:RUNE_HOME } else { Join-Path $installDir 'infer' }
    $configJsonPath = Join-Path (Join-Path $configHome 'config') 'config.json'
    $fileConfig = $null
    if (Test-Path -LiteralPath $configJsonPath) {
        try { $fileConfig = Get-Content -LiteralPath $configJsonPath -Raw | ConvertFrom-Json } catch {}
    }
    $hasInviteInFile = $fileConfig -and ($fileConfig.PSObject.Properties.Name -contains 'invite') -and -not [string]::IsNullOrWhiteSpace([string]$fileConfig.invite)
    $previousInvite = [Environment]::GetEnvironmentVariable('RUNE_POOL_INVITE')
    $hasConfigJson = Test-Path -LiteralPath $configJsonPath
    if (-not ($master -and $model) -and -not $hasConfigJson) {
        Write-Host "Next: create $configJsonPath with {`"master`": `"https://...`", `"model`": `"<model-id>`"} next to server.json, then run 'rune-infer-worker worker-setup --start-at-sign-in --offer-model-download' and 'rune-infer-worker worker-start'."
    } else {
        try {
            if (-not $previousInvite -and -not $hasInviteInFile) {
                $secret = Read-Host 'One-time worker invitation' -AsSecureString
                $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secret)
                try { $env:RUNE_POOL_INVITE = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr) }
                finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr); $secret.Dispose() }
            }
            $setupArgs = @('worker-setup')
            if ($master) { $setupArgs += @('--master', $master) }
            if ($model) { $setupArgs += @('--model', $model) }
            $setupArgs += @('--start-at-sign-in', '--offer-model-download')
            Push-Location -LiteralPath $tmp
            try {
                & $target @setupArgs
                if ($LASTEXITCODE -ne 0) { throw 'Worker enrollment failed; the worker executable is installed.' }
                & $target worker-start
                if ($LASTEXITCODE -ne 0) { throw 'Worker enrollment succeeded but the worker did not start.' }
            } finally { Pop-Location }
        } finally {
            [Environment]::SetEnvironmentVariable('RUNE_POOL_INVITE', $previousInvite, 'Process')
        }
        Write-Host "Pause with 'rune-infer-worker worker-stop' and resume with 'rune-infer-worker worker-start'."
    }
    Write-Host "Start the worker with 'rune-infer-worker serve'."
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
