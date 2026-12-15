# VHS Tape Script: Template for Rune Infer Screencasts
# Requirements: https://github.com/charmbracelet/vhs
#
# To render this tape:
#   vhs scripts/recordings/<feature>/<feature>.tape
# Or using the orchestrator:
#   bash scripts/recordings/record.sh <feature>

Output docs/demo_feature.gif

Set Shell "powershell"
Set FontSize 14
Set FontFamily "Consolas"
Set Width 1280
Set Height 760
Set LineHeight 1.15
Set Padding 20
Set Theme { "name": "Rune", "black": "#111111", "red": "#ef5555", "green": "#52d8e8", "yellow": "#e5c07b", "blue": "#3b82f6", "purple": "#c678dd", "cyan": "#52d8e8", "white": "#dedede", "brightBlack": "#777777", "brightRed": "#ef5555", "brightGreen": "#52d8e8", "brightYellow": "#e5c07b", "brightBlue": "#60a5fa", "brightPurple": "#c678dd", "brightCyan": "#52d8e8", "brightWhite": "#ffffff", "background": "#111111", "foreground": "#dedede", "cursor": "#52d8e8", "selection": "#264f78" }

# 1. Silently configure environment, launch background driver, and boot dashboard
Hide
Type "$env:RUNE_API_KEY = 'rune-demo-secure-key'"
Enter
Type "Start-Process bash -ArgumentList 'scripts/recordings/feature/driver.sh' -WindowStyle Hidden"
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

# 2. Frame 1: Dashboard starts live with initialized state
Sleep 2s

# 3. Action Sequence: Background driver issues requests to simulate workload
Sleep 15s

# 4. Hold triumphant final view on dashboard with completed requests, then exit cleanly
Sleep 4s
Type "q"
Sleep 1s
