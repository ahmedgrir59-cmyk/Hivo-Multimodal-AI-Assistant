$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$python = Join-Path $projectRoot '.venv-mediapipe\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Project-local .venv-mediapipe Python was not found.'
}

$env:PYTHONPATH = Join-Path $projectRoot 'src'
& $python -B -m multimodal_assistant
exit $LASTEXITCODE
