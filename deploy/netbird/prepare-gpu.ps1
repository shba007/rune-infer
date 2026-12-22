#Requires -Version 7.0
param([string[]] $InstalledEngines = @('llama-server','sd-server','onnx','litert','audio-cpp','crispasr','nemo-speech','sherpa-onnx','basalt','speech-cpp'))
# Regenerate the Docker catalog without changing the native catalog.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../../../code-models").Path.Replace('\','/')
$config = "$PSScriptRoot/.local/config"
$catalog = Get-Content "$PSScriptRoot/../../config/catalog.json" -Raw | ConvertFrom-Json -Depth 100
# Include standalone ONNX exports installed directly from the registry.
if ('onnx' -in $InstalledEngines) {
    $registry = Get-Content "$PSScriptRoot/../../registry/models.v2.json" -Raw | ConvertFrom-Json -Depth 100
    foreach ($entry in $registry.local_models) {
        if ($entry.engine -ne 'onnx' -or $entry.id -in $catalog.models.id) { continue }
        $files = $entry.versions.($entry.latest).files
        if ($files.Count -ne 1 -or $files[0].id -ne 'model' -or !$entry.catalog.local) { continue }
        $file = $files[0]
        $path = "$root/$($entry.install_dir)/$($file.filename)"
        if (!(Test-Path -LiteralPath $path -PathType Leaf)) { continue }
        if ((Get-Item -LiteralPath $path).Length -ne $file.size_bytes -or
            (Get-FileHash -LiteralPath $path).Hash -ne $file.sha256) {
            Write-Warning "Skipping unverified $($entry.id)"
            continue
        }
        $local = $entry.catalog.local
        $local | Add-Member -NotePropertyName path -NotePropertyValue $path -Force
        $catalog.models += [pscustomobject]@{
            id = $entry.id
            name = $entry.name
            description = $entry.description
            engine = @($entry.engine)
            capabilities = $entry.capabilities
            tasks = $entry.catalog.tasks
            local = $local
        }
    }
}
$catalog.models = @(
    foreach ($model in $catalog.models) {
        if (!$model.local.path) { continue }
        if (!($model.engine | Where-Object { $_ -in $InstalledEngines })) {
            if (Test-Path -LiteralPath $model.local.path) {
                Write-Warning "Skipping $($model.id) without a supported engine ($($model.engine -join ', '))"
            }
            continue
        }
        if ($model.capabilities -contains 'Prompted Segmentation') {
            $decoder = Join-Path (Split-Path $model.local.path) 'decoder.onnx'
            if (!(Test-Path -LiteralPath $decoder -PathType Leaf)) {
                Write-Warning "Skipping $($model.id) without $decoder"
                continue
            }
        }
        $json = $model | ConvertTo-Json -Depth 100
        $paths = [regex]::Matches($json, '"(?:\\\\\\\\\?\\\\)?[A-Za-z]:[/\\][^"]+"')
        $missing = foreach ($match in $paths) {
            $path = ($match.Value | ConvertFrom-Json).Replace('\\?\','').Replace('\','/')
            if (!$path.StartsWith("$root/") -or !(Test-Path -LiteralPath $path)) {
                $path
                continue
            }
            $linuxPath = $path.Replace("$root/",'/app/models/')
            $json = $json.Replace($match.Value, ($linuxPath | ConvertTo-Json))
        }
        if ($missing -or !$paths.Count) { Write-Warning "Skipping $($model.id) $missing"; continue }
        $json | ConvertFrom-Json -Depth 100
    }
)
if (!$catalog.models.Count) { throw 'No local models matched the Linux engines' }
New-Item -ItemType Directory -Force $config | Out-Null
$catalog | ConvertTo-Json -Depth 100 | Set-Content "$config/catalog.json"
if (!(Test-Path "$config/server.json")) { Copy-Item "$PSScriptRoot/gpu-server.json" "$config/server.json" }
Write-Host "Configured $($catalog.models.Count) models"
