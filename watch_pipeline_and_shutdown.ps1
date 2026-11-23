param(
    [int]$PollSeconds = 60,
    [int]$ShutdownDelaySeconds = 120
)

$ErrorActionPreference = 'Stop'

# One-time watcher for the current full NLP run. It shuts Windows down only
# after the launcher has written a successful completion status. A failed or
# missing run never triggers shutdown.
$ProjectRoot = Split-Path -Parent $PSCommandPath
$OutputDir = Join-Path $ProjectRoot 'outputs'
$StatusPath = Join-Path $OutputDir 'full_pipeline_task_status.json'
$WatcherStatusPath = Join-Path $OutputDir 'shutdown_after_full_pipeline.json'
$RunReportPath = Join-Path $OutputDir 'sentiment_run_report.json'

# Prevent idle sleep while this one-time watcher is alive. This is released
# automatically when the watcher exits or schedules shutdown.
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class PipelinePowerRequest {
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
'@

$ES_CONTINUOUS = [uint32]0x80000000
$ES_SYSTEM_REQUIRED = [uint32]0x00000001
$ES_AWAYMODE_REQUIRED = [uint32]0x00000040
[PipelinePowerRequest]::SetThreadExecutionState(
    $ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED -bor $ES_AWAYMODE_REQUIRED
) | Out-Null

function Write-WatcherStatus {
    param(
        [string]$State,
        [object]$PipelineStatus,
        [string]$Message
    )

    [ordered]@{
        state = $State
        updated_at = (Get-Date).ToString('o')
        message = $Message
        pipeline_state = if ($PipelineStatus) { $PipelineStatus.state } else { $null }
        pipeline_exit_code = if ($PipelineStatus) { $PipelineStatus.exit_code } else { $null }
        pipeline_log = if ($PipelineStatus) { $PipelineStatus.log_path } else { $null }
        shutdown_delay_seconds = $ShutdownDelaySeconds
        cancel_command = 'shutdown /a'
    } | ConvertTo-Json | Set-Content -LiteralPath $WatcherStatusPath -Encoding utf8
}

function Test-PipelineWorkerRunning {
    $workers = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
        Where-Object { $_.CommandLine -match 'AutomatedPipelineSystem.*run_test_pipeline\\.py|run_test_pipeline\\.py' }
    return @($workers).Count -gt 0
}

function Test-FreshCompletionReport {
    param([string]$PipelineStartedAt)

    if (-not (Test-Path -LiteralPath $RunReportPath)) {
        return $false
    }

    try {
        $startedAt = [DateTimeOffset]::Parse($PipelineStartedAt)
        $reportFile = Get-Item -LiteralPath $RunReportPath
        $report = Get-Content -LiteralPath $RunReportPath -Raw | ConvertFrom-Json
        return (
            $report.run_finished_at -and
            $reportFile.LastWriteTimeUtc -ge $startedAt.UtcDateTime
        )
    }
    catch {
        return $false
    }
}

Write-WatcherStatus -State 'watching' -PipelineStatus $null -Message 'Waiting for the full pipeline to complete successfully.'

try {
    while ($true) {
        if (-not (Test-Path -LiteralPath $StatusPath)) {
            Start-Sleep -Seconds $PollSeconds
            continue
        }

        try {
            $PipelineStatus = Get-Content -LiteralPath $StatusPath -Raw | ConvertFrom-Json
        }
        catch {
            Start-Sleep -Seconds $PollSeconds
            continue
        }

        $workerRunning = Test-PipelineWorkerRunning
        $freshReport = Test-FreshCompletionReport -PipelineStartedAt $PipelineStatus.started_at
        $succeeded = (
            ($PipelineStatus.state -eq 'completed' -and [int]$PipelineStatus.exit_code -eq 0) -or
            (-not $workerRunning -and $freshReport)
        )

        if ($succeeded) {
            $Message = "Full NLP pipeline completed successfully. Windows will shut down in $ShutdownDelaySeconds seconds. Run 'shutdown /a' to cancel."
            Write-WatcherStatus -State 'shutdown_scheduled' -PipelineStatus $PipelineStatus -Message $Message
            Start-Process -FilePath "$env:SystemRoot\System32\shutdown.exe" -ArgumentList @('/s', '/t', $ShutdownDelaySeconds, '/c', $Message)
            exit 0
        }

        if ($PipelineStatus.state -eq 'failed') {
            Write-WatcherStatus -State 'pipeline_failed_no_shutdown' -PipelineStatus $PipelineStatus -Message 'Pipeline failed; Windows will remain on for troubleshooting.'
            exit 1
        }

        if (-not $workerRunning) {
            Write-WatcherStatus -State 'pipeline_stopped_without_completion' -PipelineStatus $PipelineStatus -Message 'Worker stopped without a fresh completion report; Windows will remain on for troubleshooting.'
            exit 1
        }

        Write-WatcherStatus -State 'watching' -PipelineStatus $PipelineStatus -Message 'Pipeline is still running; idle sleep is being prevented.'
        Start-Sleep -Seconds $PollSeconds
    }
}
finally {
    [PipelinePowerRequest]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
}
