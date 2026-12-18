# Start the qwen4-infer HTTP server in the background.
#   Web chat UI : http://127.0.0.1:8090
#   OpenAI API  : http://127.0.0.1:8090/v1/chat/completions
# Stop it with: Stop-Process -Name server
# Uses the most recently built server.exe (xmake: build-xmake\, CMake: build\).
param(
    [string]$Model = 'D:\models\Qwen4-35B-A3B-GSQ-RCO-GGUF\Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf',
    [string]$Ngram = 'D:\models\Qwen4-35B-A3B-GSQ-RCO-GGUF\ngram\Qwen4-35B-A3B-ngram-BF16.gguf',
    [int]$Port = 8090,
    [int]$Mtp = 1
)
$root = Join-Path $PSScriptRoot '..'
$exe = @('build-xmake\windows\x64\release\server.exe', 'build\engine\Release\server.exe') |
    ForEach-Object { Join-Path $root $_ } | Where-Object { Test-Path $_ } |
    Sort-Object { (Get-Item $_).LastWriteTime } -Descending | Select-Object -First 1
if (-not $exe) { throw 'server.exe not found: build first (xmake, or cmake --build build --config Release)' }
$log = Join-Path $env:TEMP 'qwen4-infer-server.log'
Start-Process -WindowStyle Hidden -FilePath $exe -ArgumentList $Model, $Ngram, '--port', $Port, '--mtp', $Mtp `
    -RedirectStandardOutput $log -RedirectStandardError "$log.err"
Write-Output "qwen4-infer server starting from $exe (log: $log). Open http://127.0.0.1:$Port once the log says 'listening'."
