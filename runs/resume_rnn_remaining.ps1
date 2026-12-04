$ErrorActionPreference = "Stop"
$train = "D:\Hieu\DSC Capstone\training"
$valid = "D:\Hieu\DSC Capstone\validation"
$seed = 42
$root = "D:\Hieu\DSC Capstone\TIDMAD"
$log = Join-Path $root "results\logs\rnn_resume.log"
$env:PYTHONUNBUFFERED = "1"
Set-Location $root

function Log($msg) {
    $line = "$(Get-Date -Format o) $msg"
    Add-Content -Path $log -Value $line
    Write-Host $line
}
function Run-Step($name, $cmd) {
    Log "START $name"
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0) { Log "FAILED $name exit=$LASTEXITCODE"; exit $LASTEXITCODE }
    Log "DONE $name"
}

Log "detached continuer started"
$existing = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -match '-m rnn 4-9' }
foreach ($proc in $existing) {
    Log "Waiting for in-flight RNN 4-9 pid=$($proc.ProcessId)"
    Wait-Process -Id $proc.ProcessId -ErrorAction SilentlyContinue
    Log "In-flight RNN 4-9 pid=$($proc.ProcessId) exited"
}

if (-not (Test-Path (Join-Path $root "outputs\rnn_output\RNN_4_10.pth"))) {
    Run-Step "RNN_4-9" "python -u train_validate_models.py `"$train`" `"$valid`" -m rnn 4-9 --seed $seed -o outputs\rnn_output --scores_csv results/scores.csv"
} else {
    Log "RNN_4_10.pth present"
    $missing = @()
    foreach ($i in 4..9) {
        $f = Join-Path $root ("outputs\rnn_output\abra_validation_denoised_rnn_{0:D4}.h5" -f $i)
        if (-not (Test-Path $f) -or ((Get-Item $f).Length -lt 3500000000)) { $missing += $i }
    }
    if ($missing.Count -gt 0) {
        Run-Step "RNN_4-9_infer" "python -u train_validate_models.py `"$train`" `"$valid`" -m rnn 4-9 --seed $seed -o outputs\rnn_output --scores_csv results/scores.csv --infer_only"
    }
}
foreach ($band in @("10-14", "15-19")) {
    Run-Step "RNN_$band" "python -u train_validate_models.py `"$train`" `"$valid`" -m rnn $band --seed $seed -o outputs\rnn_output --scores_csv results/scores.csv"
}
Log "ALL_RNN_DONE"
