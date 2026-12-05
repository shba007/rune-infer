# VHS Tape Script: Rune Infer 60-second Terminal Screencast
# Requirements: https://github.com/charmbracelet/vhs
#
# To render this tape into public/demo.gif:
#   vhs demos/overview/overview.tape
# Or run:
#   bash demos/record.sh overview

Output public/demo.gif

Set Shell "powershell"
Set FontSize 14
Set FontFamily "Consolas"
Set Width 1280
Set Height 760
Set LineHeight 1.15
Set Padding 20
Set Theme "Catppuccin Mocha"

# 1. Silently configure environment, launch background driver, and boot dashboard
Hide
Type "$env:RUNE_API_KEY = 'rune-demo-secure-key'"
Enter
Type "Start-Process bash -ArgumentList 'demos/overview/driver.sh' -WindowStyle Hidden"
Enter
Type "$env:RUNE_REGISTRATION_KEY = [guid]::NewGuid().ToString('N'); $env:RUNE_MASTER_HOME = Join-Path $PWD 'target/demo-master'"
Enter
Type "$env:RUNE_MASTER_URL = 'http://127.0.0.1:8081'; $env:RUNE_WORKER_URL = 'http://127.0.0.1:8080'"
Enter
Type "$worker = Start-Process .\target\release\rune-infer-worker.exe -ArgumentList 'serve --config config --host 127.0.0.1 --port 8080' -WindowStyle Hidden -PassThru"
Enter
Type "try { .\target\release\rune-infer-master.exe serve --port 8081 } finally { Stop-Process -Id $worker.Id -ErrorAction SilentlyContinue }"
Enter
Sleep 1500ms
Show

# 2. Frame 1: Dashboard starts live with 0 models loaded and green 🔒 API key required badge
Sleep 2s

# 3. Request 1 arrives: lazy-loading Qwen3.8 27B (VRAM rises to ~13.8 GB)
Sleep 20s

# 4. Request 2 arrives: LRU eviction of Qwen, Bonsai loads safely within 16GB limit
Sleep 22s

# 5. Hold triumphant final view with both completed requests, then exit cleanly
Sleep 4s
Type "q"
Sleep 1s
