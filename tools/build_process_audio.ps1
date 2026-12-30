param([string]$OutputDirectory = "publish")
$ErrorActionPreference = "Stop"

$project = Join-Path $PSScriptRoot "ProcessAudioCapture"
$env:DOTNET_CLI_HOME = Join-Path $project ".dotnet-home"
$env:NUGET_PACKAGES = Join-Path $project ".nuget"
$env:DOTNET_SKIP_FIRST_TIME_EXPERIENCE = "1"
$env:DOTNET_CLI_TELEMETRY_OPTOUT = "1"

Push-Location $project
try {
    $nugetConfig = Join-Path $project "NuGet.Config"
    dotnet publish `
        -c Release `
        -r win-x64 `
        --self-contained true `
        -o $OutputDirectory `
        "-p:DebugType=None" `
        "-p:RestoreConfigFile=$nugetConfig"
    if ($LASTEXITCODE -ne 0) {
        throw "dotnet publish failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

Write-Host "Published to $OutputDirectory"
