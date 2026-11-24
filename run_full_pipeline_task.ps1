param(
    [switch]$IncludeIntent
)

$ErrorActionPreference = 'Stop'

# Durable launcher for the long full-data run. It is intended to be called by
# Windows Task Scheduler or directly from PowerShell, while all progress remains
# available under outputs/.
$ProjectRoot = Split-Path -Parent $PSCommandPath
$PythonExe = Join-Path $ProjectRoot 'venv\Scripts\python.exe'
$Pipeline = Join-Path $ProjectRoot 'run_test_pipeline.py'
$IntentCommand = Join-Path $ProjectRoot 'manage.py'
$OutputDir = Join-Path $ProjectRoot 'outputs'
$Timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$LogPath = Join-Path $OutputDir ("full_pipeline_" + $Timestamp + ".log")
$StatusPath = Join-Path $OutputDir 'full_pipeline_task_status.json'
$StartedAt = (Get-Date).ToString('o')

if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "Python executable not found: $PythonExe"
}
if (-not (Test-Path -LiteralPath $Pipeline)) {
    throw "Pipeline entry point not found: $Pipeline"
}

New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null

$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$env:NLP_MAX_COMMENTS = ''
$env:QWEN_1_7B_ENABLED = '1'
$env:QWEN_REVIEW = '1'
$env:QWEN4B_BACKEND = 'qlora'

[ordered]@{
    state = 'running'
    started_at = $StartedAt
    finished_at = $null
    exit_code = $null
    log_path = $LogPath
    pipeline = $Pipeline
    max_comments = $null
    qwen_1_7b_enabled = $true
    qwen4b_review_enabled = $true
    qwen4b_backend = 'qlora'
    include_intent = [bool]$IncludeIntent
} | ConvertTo-Json | Set-Content -LiteralPath $StatusPath -Encoding utf8

$ExitCode = 1
try {
    # Transformers/tqdm writes progress bars to stderr. Invoke through cmd.exe
    # so that stderr is logged rather than interpreted by PowerShell as a
    # terminating NativeCommandError under Task Scheduler.
    $PipelineCommand = '""{0}" -u "{1}" 1>> "{2}" 2>&1"' -f `
        $PythonExe, $Pipeline, $LogPath
    & $env:ComSpec /d /c $PipelineCommand
    $ExitCode = $LASTEXITCODE
    if ($ExitCode -eq 0 -and $IncludeIntent) {
        Add-Content -LiteralPath $LogPath -Encoding utf8 -Value "`n[POST-NLP] Running purchase intent and affiliate recommendations..."
        $IntentShellCommand = '""{0}" -u "{1}" process_purchase_intent 1>> "{2}" 2>&1"' -f `
            $PythonExe, $IntentCommand, $LogPath
        & $env:ComSpec /d /c $IntentShellCommand
        $ExitCode = $LASTEXITCODE
    }
}
catch {
    $_ | Out-String | Add-Content -LiteralPath $LogPath -Encoding utf8
    $ExitCode = 1
}

$State = if ($ExitCode -eq 0) { 'completed' } else { 'failed' }
[ordered]@{
    state = $State
    started_at = $StartedAt
    finished_at = (Get-Date).ToString('o')
    exit_code = $ExitCode
    log_path = $LogPath
    pipeline = $Pipeline
    max_comments = $null
    qwen_1_7b_enabled = $true
    qwen4b_review_enabled = $true
    qwen4b_backend = 'qlora'
    include_intent = [bool]$IncludeIntent
} | ConvertTo-Json | Set-Content -LiteralPath $StatusPath -Encoding utf8

exit $ExitCode
