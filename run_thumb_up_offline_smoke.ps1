$ErrorActionPreference = 'Stop'

$projectRoot = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$fixtureFolder = Join-Path $projectRoot 'testdata\mediapipe'
$fixturePath = Join-Path $fixtureFolder 'thumb_up.jpg'
$jsonPath = Join-Path $fixtureFolder 'thumb_up.smoke.json'
$evidencePath = Join-Path $fixtureFolder 'thumb_up.smoke.txt'
$pythonPath = Join-Path $projectRoot '.venv-mediapipe\Scripts\python.exe'
$expectedFixtureHash = '5d673c081ab13b8a1812269ff57047066f9c33c07db5f4178089e8cb3fdc0291'

function Write-ResultFiles([object]$record) {
    $json = $record | ConvertTo-Json -Depth 6
    $plain = @(
        "result=$($record.result)"
        "runner_exit_code=$($record.runner_exit_code)"
        "fixture_bytes=$($record.fixture_bytes)"
        "fixture_sha256=$($record.fixture_sha256)"
        "network_preflight=$($record.network_preflight)"
        "adapter_count=$($record.adapter_count)"
        "non_loopback_adapter_count=$($record.non_loopback_adapter_count)"
        "disconnected_adapter_count=$($record.disconnected_adapter_count)"
        "ip_interface_count=$($record.non_loopback_ip_interface_count)"
        "non_loopback_route_count=$($record.non_loopback_route_count)"
        "external_default_route_count=$($record.external_default_route_count)"
        "runner_summary=$($record.runner_summary)"
    ) -join [Environment]::NewLine
    [IO.File]::WriteAllText($jsonPath, $json + [Environment]::NewLine, [Text.UTF8Encoding]::new($false))
    [IO.File]::WriteAllText($evidencePath, $plain + [Environment]::NewLine, [Text.UTF8Encoding]::new($false))
}

function Stop-Safely([string]$reason, [object]$record) {
    $record.result = 'blocked'
    $record.runner_exit_code = 20
    $record.network_preflight = $reason
    Write-ResultFiles $record
    Write-Output "OFFLINE_PREFLIGHT_BLOCKED reason=$reason summary=$jsonPath"
    exit 20
}

$record = [ordered]@{
    result = 'not_started'
    runner_exit_code = $null
    fixture = 'testdata/mediapipe/thumb_up.jpg'
    fixture_bytes = $null
    fixture_sha256 = $null
    network_preflight = 'not_checked'
    adapter_count = 0
    non_loopback_adapter_count = 0
    disconnected_adapter_count = 0
    non_loopback_ip_interface_count = 0
    non_loopback_route_count = 0
    external_default_route_count = 0
    runner_summary = 'not_run'
}

if ($projectRoot -ne $PSScriptRoot) {
    throw 'Project root could not be resolved consistently.'
}
foreach ($directory in @($projectRoot, (Join-Path $projectRoot 'testdata'), $fixtureFolder)) {
    if (Test-Path -LiteralPath $directory) {
        $item = Get-Item -LiteralPath $directory -Force
        if (-not $item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw 'Fixture path contains a non-directory or reparse point.'
        }
        $resolved = (Resolve-Path -LiteralPath $directory).Path
        if (-not $resolved.StartsWith($projectRoot + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase) -and $resolved -ne $projectRoot) {
            throw 'Fixture path resolved outside the project.'
        }
    }
}
if (-not (Test-Path -LiteralPath $fixturePath -PathType Leaf)) { throw 'Pinned fixture is missing.' }
if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) { throw 'Project-local .venv-mediapipe Python is missing.' }
if ((Test-Path -LiteralPath $jsonPath) -or (Test-Path -LiteralPath $evidencePath)) {
    throw 'Refusing to overwrite an existing smoke summary.'
}
$fixture = Get-Item -LiteralPath $fixturePath
if (($fixture.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
    -not $fixture.FullName.StartsWith($fixtureFolder + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Fixture file is a reparse point or resolved outside the fixture folder.'
}
$hash = (Get-FileHash -LiteralPath $fixturePath -Algorithm SHA256).Hash.ToLowerInvariant()
$record.fixture_bytes = $fixture.Length
$record.fixture_sha256 = $hash
if ($fixture.Length -ne 80388 -or $hash -ne $expectedFixtureHash) {
    Stop-Safely 'fixture_integrity_mismatch' $record
}

try {
    $adapters = @(Get-NetAdapter -IncludeHidden -ErrorAction Stop)
    if ($adapters.Count -eq 0) { Stop-Safely 'adapter_inventory_empty' $record }
    $loopbackAdapters = @($adapters | Where-Object {
        $_.Name -match '(?i)loopback' -or $_.InterfaceDescription -match '(?i)loopback'
    })
    $loopbackIndices = @($loopbackAdapters | ForEach-Object { [int]$_.ifIndex })
    $nonLoopbackAdapters = @($adapters | Where-Object {
        $_.Name -notmatch '(?i)loopback' -and $_.InterfaceDescription -notmatch '(?i)loopback'
    })
    if ($nonLoopbackAdapters.Count -eq 0) { Stop-Safely 'non_loopback_adapter_inventory_empty' $record }
    $record.adapter_count = $adapters.Count
    $record.non_loopback_adapter_count = $nonLoopbackAdapters.Count
    $allowedDownStates = @('Disconnected', 'Disabled', 'Not Present')
    $unknownAdapters = @($nonLoopbackAdapters | Where-Object { [string]$_.Status -notin $allowedDownStates })
    if ($unknownAdapters.Count -gt 0) { Stop-Safely 'non_loopback_adapter_not_confirmed_down' $record }
    $record.disconnected_adapter_count = $nonLoopbackAdapters.Count

    $ipInterfaces = @(
        (Get-NetIPInterface -AddressFamily IPv4 -ErrorAction Stop)
        (Get-NetIPInterface -AddressFamily IPv6 -ErrorAction Stop)
    )
    if ($ipInterfaces.Count -eq 0) { Stop-Safely 'ip_interface_inventory_empty' $record }
    $nonLoopbackIp = @($ipInterfaces | Where-Object {
        $_.InterfaceAlias -notmatch '(?i)loopback' -and [int]$_.InterfaceIndex -notin $loopbackIndices
    })
    if ($nonLoopbackIp.Count -eq 0) { Stop-Safely 'non_loopback_ip_interface_inventory_empty' $record }
    $record.non_loopback_ip_interface_count = $nonLoopbackIp.Count
    $adapterIndices = @($nonLoopbackAdapters | ForEach-Object { [int]$_.ifIndex })
    if (@($nonLoopbackIp | Where-Object { [int]$_.InterfaceIndex -notin $adapterIndices }).Count -gt 0) {
        Stop-Safely 'unmatched_ip_interface' $record
    }
    if (@($nonLoopbackIp | Where-Object { [string]$_.ConnectionState -ne 'Disconnected' }).Count -gt 0) {
        Stop-Safely 'non_loopback_ip_interface_not_confirmed_disconnected' $record
    }

    $routes = @(
        (Get-NetRoute -AddressFamily IPv4 -ErrorAction Stop)
        (Get-NetRoute -AddressFamily IPv6 -ErrorAction Stop)
    )
    $externalDefaults = @($routes | Where-Object {
        $_.DestinationPrefix -in @('0.0.0.0/0', '::/0') -and [int]$_.ifIndex -notin $loopbackIndices
    })
    $nonLoopbackRoutes = @($routes | Where-Object { [int]$_.ifIndex -notin $loopbackIndices })
    $record.non_loopback_route_count = $nonLoopbackRoutes.Count
    $record.external_default_route_count = $externalDefaults.Count
    if ($nonLoopbackRoutes.Count -gt 0) { Stop-Safely 'non_loopback_route_present' $record }
} catch {
    if ($record.network_preflight -ne 'not_checked') { throw }
    Stop-Safely 'network_state_unavailable_or_unverified' $record
}

$record.network_preflight = 'passed_read_only_all_non_loopback_interfaces_disconnected'
$oldPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path $projectRoot 'src'
    $runnerOutput = @(& $pythonPath -B -m multimodal_assistant.mediapipe_fixture_smoke --fixture $fixturePath --expected-hands 1 2>$null)
    $runnerExit = $LASTEXITCODE
} finally {
    $env:PYTHONPATH = $oldPythonPath
}
$record.runner_exit_code = $runnerExit
if ($runnerExit -eq 0 -and $runnerOutput.Count -eq 1) {
    try {
        $report = $runnerOutput[0] | ConvertFrom-Json -ErrorAction Stop
        $record.result = 'runner_completed'
        $record.runner_summary = [ordered]@{
            outcome = $report.outcome
            hand_counts = $report.hand_counts
            landmark_counts = $report.landmark_counts
            dispatch = $report.dispatch
            image_saved = $report.image_saved
        }
    } catch {
        $record.result = 'invalid_runner_summary'
        $record.runner_summary = 'runner output was not valid expected JSON'
        $record.runner_exit_code = 21
    }
} else {
    $record.result = 'runner_failed'
    $record.runner_summary = 'runner returned nonzero or unexpected output; raw output omitted'
}
Write-ResultFiles $record
Write-Output "SMOKE_RESULT=$($record.result) EXIT=$($record.runner_exit_code) SUMMARY=$jsonPath EVIDENCE=$evidencePath"
exit ([int]$record.runner_exit_code)
