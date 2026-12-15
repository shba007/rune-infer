$ErrorActionPreference = 'Stop'
$baseUrl = 'http://127.0.0.1:18081'
$headers = @{ Authorization = 'Bearer rune-demo-secure-key' }

# Wait for headless master to be ready
$deadline = (Get-Date).AddSeconds(20)
while ((Get-Date) -lt $deadline) {
  try {
    if (Invoke-RestMethod -Uri "$baseUrl/health" -TimeoutSec 2) { break }
  } catch {}
  Start-Sleep -Milliseconds 250
}
Start-Sleep -Milliseconds 500

Clear-Host
Write-Host ""
Write-Host "  [ Master Dashboard ]   " -ForegroundColor DarkGray -NoNewline
Write-Host "[ > CLI Client · /v1/chat/completions ]" -ForegroundColor Cyan
Write-Host ("  " + ("-" * 78)) -ForegroundColor DarkGray
Write-Host ""

function Ask-Model($modelId, $engineLabel, $prompt) {
  Write-Host "  Model : " -ForegroundColor DarkGray -NoNewline
  Write-Host "$modelId" -ForegroundColor Cyan -NoNewline
  Write-Host " ($engineLabel)" -ForegroundColor Blue
  Write-Host "  User  : " -ForegroundColor DarkGray -NoNewline
  Write-Host $prompt -ForegroundColor White

  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  $body = @{
    model = $modelId
    messages = @(@{ role = 'user'; content = $prompt })
    max_tokens = 64
    reasoning_effort = 'none'
  } | ConvertTo-Json -Depth 5

  $res = Invoke-RestMethod -Uri "$baseUrl/v1/chat/completions" -Method Post -Headers $headers -ContentType 'application/json' -Body $body -TimeoutSec 60
  $sw.Stop()
  $answer = ($res.choices[0].message.content -replace '\s+', ' ').Trim()

  Write-Host "  Reply : " -ForegroundColor Cyan -NoNewline
  Write-Host $answer -ForegroundColor Gray
  Write-Host ("          ({0:N1}s · {1} -> {2} tokens)" -f $sw.Elapsed.TotalSeconds, $res.usage.prompt_tokens, $res.usage.completion_tokens) -ForegroundColor DarkGray
  Write-Host ""
}

Ask-Model 'qwen4-35b-a3b-nvfp4' 'basalt · NVFP4' 'Why is local inference important for privacy? Answer in one sentence.'
Ask-Model 'qwen3.5-4b-q4-k-m' 'llama-cpp · GGUF' 'Give one benefit of routing multiple AI engines behind a single gateway.'
