<#
.SYNOPSIS
Passively record UFactory Studio status reports without sending robot commands.
.EXAMPLE
.\scripts\record_arm_trajectory.ps1 -DurationSeconds 60 -Label cube_pick
#>
[CmdletBinding()]
param(
    [string]$RobotIP = '192.168.1.220',
    [ValidateRange(0, 86400)][double]$DurationSeconds = 0,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Label = 'manual_pose',
    [string]$OutputRoot = (Join-Path $PSScriptRoot '..\assets\calibration\manual_trajectories')
)

$ErrorActionPreference = 'Stop'
$started = [DateTimeOffset]::UtcNow
$sessionName = '{0}_{1}' -f $started.ToString('yyyyMMddTHHmmssfffZ'), $Label
$directory = Join-Path $OutputRoot $sessionName
$null = New-Item -ItemType Directory -Path $directory -ErrorAction Stop
$utf8 = [Text.UTF8Encoding]::new($false)
$writer = [IO.StreamWriter]::new((Join-Path $directory 'reports.jsonl'), $false, $utf8)
$writer.AutoFlush = $true
$socket = [Net.WebSockets.ClientWebSocket]::new()
$socket.Options.KeepAliveInterval = [TimeSpan]::FromSeconds(5)
$deadline = [Threading.CancellationTokenSource]::new()
$deadline.CancelAfter([TimeSpan]::FromSeconds(10))
$reportCount = 0
$statusCount = 0
$stopReason = 'completed'
$failure = $null

try {
    $uri = [Uri]('ws://{0}:18333/ws?channel=prod&lang=en&v=1&id={1}' -f $RobotIP, $sessionName)
    $null = $socket.ConnectAsync($uri, $deadline.Token).GetAwaiter().GetResult()
    $captureStarted = [DateTimeOffset]::UtcNow
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $deadline.CancelAfter([TimeSpan]::FromSeconds([Math]::Max(10, $DurationSeconds)))
    $lastHeartbeat = 0.0
    Write-Host ('Recording {0} for {1} seconds: {2}' -f $RobotIP, $DurationSeconds, $directory)
    $buffer = [byte[]]::new(262144)
    $segment = [ArraySegment[byte]]::new($buffer)
    while ($DurationSeconds -eq 0 -or $watch.Elapsed.TotalSeconds -lt $DurationSeconds) {
        # Studio's heartbeat maintains this reporting connection; it does not control the arm.
        if ($watch.Elapsed.TotalSeconds - $lastHeartbeat -ge 3) {
            $ping = @{ id = 'recorder-heartbeat'; cmd = 'heartbeat'; data = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() } | ConvertTo-Json -Compress
            $pingBytes = [Text.Encoding]::UTF8.GetBytes($ping)
            $null = $socket.SendAsync([ArraySegment[byte]]::new($pingBytes), [Net.WebSockets.WebSocketMessageType]::Text, $true, $deadline.Token).GetAwaiter().GetResult()
            $lastHeartbeat = $watch.Elapsed.TotalSeconds
        }
        $stream = [IO.MemoryStream]::new()
        try {
            do {
                $received = $socket.ReceiveAsync($segment, $deadline.Token).GetAwaiter().GetResult()
                if ($received.MessageType -eq [Net.WebSockets.WebSocketMessageType]::Close) { throw 'Controller closed the reporting connection.' }
                $stream.Write($buffer, 0, $received.Count)
                if ($stream.Length -gt 4194304) { throw 'Controller report exceeds 4 MiB.' }
            } until ($received.EndOfMessage)
            $message = [Text.Encoding]::UTF8.GetString($stream.ToArray()) | ConvertFrom-Json
        } finally { $stream.Dispose() }
        $entry = [ordered]@{
            received_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
            elapsed_seconds = $watch.Elapsed.TotalSeconds
            message = $message
        }
        $writer.WriteLine(($entry | ConvertTo-Json -Depth 40 -Compress))
        $reportCount++
        if ($message.cmd -eq 'devices_status_report') {
            $statusCount++
            if ($DurationSeconds -eq 0) { break }
        }
    }
} catch {
    if ($deadline.IsCancellationRequested -and $DurationSeconds -gt 0 -and $null -ne $watch -and $watch.Elapsed.TotalSeconds -ge $DurationSeconds) {
        $stopReason = 'duration_elapsed'
    } else {
        $stopReason = 'error'
        $failure = $_
    }
} finally {
    $writer.Dispose()
    $socket.Abort()
    $socket.Dispose()
    $deadline.Dispose()
    $manifest = [ordered]@{
        schema_version = 1
        label = $Label
        robot_ip = $RobotIP
        control_url = ('http://{0}:18333/control?lang=en&channel=prod' -f $RobotIP)
        requested_duration_seconds = $DurationSeconds
        capture_started_at_utc = $(if ($null -ne $captureStarted) { $captureStarted.ToString('o') } else { $null })
        finished_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
        elapsed_seconds = $(if ($null -ne $watch) { $watch.Elapsed.TotalSeconds } else { 0 })
        status_report_count = $statusCount
        total_message_count = $reportCount
        stop_reason = $stopReason
        error = $(if ($null -ne $failure) { $failure.ToString() } else { $null })
        reports_file = 'reports.jsonl'
        robot_commands_sent = @()
        transport_messages_sent = @('heartbeat')
        sampling = 'Controller Studio reports at their native rate; not a fixed-rate motor trajectory.'
    }
    [IO.File]::WriteAllText((Join-Path $directory 'manifest.json'), ($manifest | ConvertTo-Json -Depth 10), $utf8)
    Write-Host ('Saved {0} status reports to {1}' -f $statusCount, $directory)
}
if ($null -ne $failure) { throw $failure }
if ($statusCount -eq 0) { throw 'No arm status reports received; inspect the manifest and raw reports.' }
