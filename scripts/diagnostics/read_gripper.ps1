<# Read only gripper firmware and position through the existing Studio server. #>
[CmdletBinding()]
param(
    [string]$RobotIP = '192.168.1.220',
    [Parameter(Mandatory=$true)][string]$OutputFile
)
$ErrorActionPreference = 'Stop'
$socket = [Net.WebSockets.ClientWebSocket]::new()
$timeout = [Threading.CancellationTokenSource]::new(15000)
$queries = @(
    @{ id = 'hardware-gripper-version'; cmd = 'xarm_get_gripper_version'; data = @{ userId = 'test'; version = 'xarm7' } },
    @{ id = 'hardware-gripper-position'; cmd = 'xarm_get_gripper_position'; data = @{ userId = 'test'; version = 'xarm7'; autoClearError = $false } }
)
$responses = @{}
$reports = @()
try {
    $uri = [Uri]('ws://{0}:18333/ws?channel=prod&lang=en&v=1&id=hardware-gripper-readonly' -f $RobotIP)
    $null = $socket.ConnectAsync($uri, $timeout.Token).GetAwaiter().GetResult()
    foreach ($query in $queries) {
        $bytes = [Text.Encoding]::UTF8.GetBytes(($query | ConvertTo-Json -Depth 8 -Compress))
        $null = $socket.SendAsync([ArraySegment[byte]]::new($bytes), [Net.WebSockets.WebSocketMessageType]::Text, $true, $timeout.Token).GetAwaiter().GetResult()
    }
    $buffer = [byte[]]::new(262144)
    while ($responses.Count -lt $queries.Count) {
        $stream = [IO.MemoryStream]::new()
        try {
            do {
                $received = $socket.ReceiveAsync([ArraySegment[byte]]::new($buffer), $timeout.Token).GetAwaiter().GetResult()
                if ($received.MessageType -eq [Net.WebSockets.WebSocketMessageType]::Close) { throw 'Controller closed connection.' }
                $stream.Write($buffer, 0, $received.Count)
                if ($stream.Length -gt 4194304) { throw 'Report exceeds 4 MiB.' }
            } until ($received.EndOfMessage)
            $message = [Text.Encoding]::UTF8.GetString($stream.ToArray()) | ConvertFrom-Json
        } finally { $stream.Dispose() }
        $entry = @{ received_at_utc = [DateTimeOffset]::UtcNow.ToString('o'); message = $message }
        if ($message.type -eq 'response' -and $message.id -in $queries.id) {
            $responses[$message.id] = $entry
        } elseif ($message.cmd -eq 'devices_info_report') { $reports += $entry }
    }
} finally {
    $socket.Abort()
    $socket.Dispose()
    $timeout.Dispose()
    $record = [ordered]@{
        schema_version = 1
        robot_ip = $RobotIP
        saved_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
        queries = $queries
        responses = $responses
        identity_reports = $reports
        mutating_commands_sent = @()
        automatic_error_clear_requested = $false
    }
    $utf8 = [Text.UTF8Encoding]::new($false)
    [IO.File]::WriteAllText($OutputFile, ($record | ConvertTo-Json -Depth 30), $utf8)
}
$responses | ConvertTo-Json -Depth 20
if (@($responses.Values | Where-Object { $_.message.code -ne 0 }).Count -gt 0) {
    throw 'A gripper read query failed; inspect the saved responses.'
}
