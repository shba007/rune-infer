# VHS Tape Script: Rune Infer Unified Multi-Engine Terminal Screencast
# Requirements: https://github.com/charmbracelet/vhs
#
# To render this tape into public/demo.gif:
#   vhs scripts/recordings/overview/overview.tape
# Or run:
#   bash scripts/recordings/record.sh overview

Output public/demo.gif

Set Shell "powershell"
Set FontSize 18
Set FontFamily "Consolas"
Set Width 1920
Set Height 1080
Set LineHeight 1.15
Set Padding 24
Set Theme { "name": "Rune", "black": "#111111", "red": "#ef5555", "green": "#52d8e8", "yellow": "#e5c07b", "blue": "#3b82f6", "purple": "#c678dd", "cyan": "#52d8e8", "white": "#dedede", "brightBlack": "#777777", "brightRed": "#ef5555", "brightGreen": "#52d8e8", "brightYellow": "#e5c07b", "brightBlue": "#60a5fa", "brightPurple": "#c678dd", "brightCyan": "#52d8e8", "brightWhite": "#ffffff", "background": "#111111", "foreground": "#dedede", "cursor": "#52d8e8", "selection": "#264f78" }

# 1. Silently configure environment, launch background driver, and boot dashboard
Hide
Type "$env:RUNE_API_KEY = 'rune-demo-secure-key'"
Enter
Type "Start-Process bash -ArgumentList 'scripts/recordings/overview/driver.sh' -WindowStyle Hidden"
Enter
Type "$env:RUNE_REGISTRATION_KEY = [guid]::NewGuid().ToString('N'); $env:RUNE_MASTER_HOME = Join-Path $PWD 'target/demo-master'"
Enter
Type "$env:RUNE_MASTER_URL = 'http://127.0.0.1:18081'; $env:RUNE_WORKER_URL = 'http://127.0.0.1:18080'"
Enter
Type "$worker = Start-Process .\target\release\rune-infer-worker.exe -ArgumentList 'serve --config config --host 127.0.0.1 --port 18080' -WindowStyle Hidden -PassThru"
Enter
Type ".\target\release\rune-infer-master.exe serve --port 18081"
Enter
Sleep 2500ms
Show

# 2. Frame 1: Workers view showing registered local worker
Sleep 1500ms

# 3. Switch to Overview: Embeddings -> TTS -> STT -> Chat (llama-cpp) -> Qwen4 starts loading (basalt)
Type "o"
Sleep 27s

# 4. Tour Catalog, Benchmarks, Engines, Disk Usage, and Logs while Qwen4 35B loads
Type "m"
Sleep 3500ms
Type "b"
Sleep 3500ms
Type "e"
Sleep 3500ms
Type "d"
Sleep 3s
Type "l"
Sleep 3s

# 5. Return to Overview as Qwen4 35B (basalt) completes alongside all 4 engines
Type "o"
Sleep 38s

# 6. Switch tab to CLI Client: query warm Qwen4 (basalt) and Qwen3.5 (llama-cpp) with clear model labels
Hide
Type "q"
Sleep 500ms
Type "$masterHeadless = Start-Process .\target\release\rune-infer-master.exe -ArgumentList 'serve --port 18081 --headless' -WindowStyle Hidden -PassThru"
Enter
Type "try { .\scripts\recordings\overview\cli_qa.ps1 } finally { Stop-Process -Id $masterHeadless.Id -ErrorAction SilentlyContinue; Stop-Process -Id $worker.Id -ErrorAction SilentlyContinue }"
Enter
Sleep 1500ms
Show
Sleep 12s
