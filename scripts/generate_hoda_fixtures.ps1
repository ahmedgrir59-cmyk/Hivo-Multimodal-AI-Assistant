$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$fixtureDirectory = Join-Path $projectRoot 'testdata\vosk-hoda-smoke'
if (Test-Path -LiteralPath $fixtureDirectory) {
    throw "Refusing to overwrite existing fixture directory: $fixtureDirectory"
}

Add-Type -AssemblyName System.Speech
$synthesizer = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $voice = $synthesizer.GetInstalledVoices() |
        Where-Object {
            $_.Enabled -and
            $_.VoiceInfo.Name -eq 'Microsoft Hoda' -and
            $_.VoiceInfo.Culture.Name -eq 'ar-EG'
        } |
        Select-Object -First 1
    if (-not $voice) {
        throw 'Enabled Microsoft Hoda ar-EG voice was not found.'
    }

    $synthesizer.SelectVoice($voice.VoiceInfo.Name)
    $synthesizer.Rate = 0
    New-Item -ItemType Directory -Path $fixtureDirectory | Out-Null

    $phrases = @(
        [pscustomobject]@{ Name = '01_scroll_up'; Text = 'اطلع فوق' }
        [pscustomobject]@{ Name = '02_scroll_down'; Text = 'انزل تحت' }
        [pscustomobject]@{ Name = '03_emergency_stop'; Text = 'وقّف' }
        [pscustomobject]@{ Name = '04_negated_scroll'; Text = 'ما تطلعش فوق' }
    )

    foreach ($phrase in $phrases) {
        $outputPath = Join-Path $fixtureDirectory ($phrase.Name + '.wav')
        if (Test-Path -LiteralPath $outputPath) {
            throw "Refusing to overwrite existing fixture: $outputPath"
        }
        $synthesizer.SetOutputToWaveFile($outputPath)
        $synthesizer.Speak($phrase.Text)
        $synthesizer.SetOutputToNull()
    }

    Get-ChildItem -LiteralPath $fixtureDirectory -File |
        Select-Object Name, Length |
        ConvertTo-Json -Depth 3
}
finally {
    $synthesizer.SetOutputToNull()
    $synthesizer.Dispose()
}
