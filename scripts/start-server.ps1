# Start the qwen4-infer HTTP server in the background.
#   Web chat UI : http://127.0.0.1:8090
#   OpenAI API  : http://127.0.0.1:8090/v1/chat/completions
# Stop it with: Stop-Process -Name server
param(
    [string]$Model = 'D:\models\Qwen4-35B-A3B-GSQ-RCO-GGUF\Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf',
    [string]$Ngram = 'D:\models\Qwen4-35B-A3B-GSQ-RCO-GGUF\ngram\Qwen4-35B-A3B-ngram-BF16.gguf',
    [int]$Port = 8090
)
$exe = Join-Path $PSScriptRoot '..\build\engine\Release\server.exe'
$log = Join-Path $env:TEMP 'qwen4-infer-server.log'
Start-Process -WindowStyle Hidden -FilePath $exe -ArgumentList $Model, $Ngram, '--port', $Port `
    -RedirectStandardOutput $log -RedirectStandardError "$log.err"
Write-Output "qwen4-infer server starting (log: $log). Open http://127.0.0.1:$Port once the log says 'listening'."
