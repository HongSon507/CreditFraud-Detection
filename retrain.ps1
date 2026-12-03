<#
.SYNOPSIS
    Track updated dataset / parameters with DVC, upload raw data to GCS, and
    push to GitHub to trigger the automated Continuous Training workflow.

.EXAMPLE
    .\retrain.ps1
    Tracks any changes in data/creditcard_2023.csv or params.yaml, pushes raw
    data to GCS, and pushes a commit to main so GitHub Actions retrains the model.

.EXAMPLE
    .\retrain.ps1 -DataFile C:\Downloads\new_creditcard.csv
    Replaces data/creditcard_2023.csv with the new CSV file, versions it with
    DVC, uploads it to GCS, and triggers GitHub Actions retraining.

.EXAMPLE
    .\retrain.ps1 -Local
    Runs dvc repro and the model quality gate locally before pushing all
    artifacts to GCS and GitHub.
#>

[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [string]$DataFile = "",

    [Parameter(Mandatory = $false)]
    [string]$CommitMessage = "chore(data): update dataset/params to trigger retraining",

    [Parameter(Mandatory = $false)]
    [switch]$Local
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $RepoRoot

try {
    $Python = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }
    $Dvc    = if (Test-Path ".\.venv\Scripts\dvc.exe")    { ".\.venv\Scripts\dvc.exe" }    else { "dvc" }

    $InputPath = (& $Python -c "import yaml; print(yaml.safe_load(open('params.yaml', encoding='utf-8'))['preprocess']['input'])").Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($InputPath)) {
        throw "Could not read preprocess.input from params.yaml."
    }
    $TargetCsv = $InputPath -replace '/', '\'
    $TargetDvc = "$InputPath.dvc"

    if ($DataFile -ne "") {
        if (-not (Test-Path $DataFile)) {
            throw "Input data file not found: $DataFile"
        }
        $ResolvedSource = (Resolve-Path $DataFile).Path
        $ResolvedTarget = Join-Path $RepoRoot $TargetCsv
        if ($ResolvedSource -ne $ResolvedTarget) {
            Write-Host "==> Copying $ResolvedSource -> $TargetCsv ..."
            New-Item -ItemType Directory -Force -Path (Split-Path $TargetCsv) | Out-Null
            Copy-Item -Path $ResolvedSource -Destination $TargetCsv -Force
        }
    }

    if (-not (Test-Path $TargetCsv)) {
        throw "Dataset not found at $TargetCsv. Place the CSV there or pass -DataFile <path>."
    }

    Write-Host "==> Updating DVC pointer for $TargetCsv ..."
    & $Dvc add $TargetCsv
    if ($LASTEXITCODE -ne 0) { throw "dvc add failed." }

    if ($Local) {
        # Snapshot the current production model (champion) before dvc repro overwrites it.
        $GateArgs = @()
        if ((Test-Path "models\fraud_pipeline.onnx") -and (Test-Path "models\metrics.json")) {
            $ChampionDir = Join-Path $env:TEMP "fraud_champion"
            if (Test-Path $ChampionDir) { Remove-Item -Recurse -Force $ChampionDir }
            New-Item -ItemType Directory -Force -Path $ChampionDir | Out-Null
            Copy-Item "models\fraud_pipeline.onnx", "models\metrics.json" -Destination $ChampionDir
            $GateArgs += @("--champion-dir", $ChampionDir)
        }

        Write-Host "==> Running full DVC pipeline locally (dvc repro) ..."
        & $Dvc repro
        if ($LASTEXITCODE -ne 0) { throw "dvc repro failed." }

        Write-Host "==> Evaluating model quality gate (python -m src.gate) ..."
        & $Python -m src.gate --metrics models/metrics.json --params-file params.yaml @GateArgs
        if ($LASTEXITCODE -ne 0) { throw "Model quality gate failed; aborting push." }

        Write-Host "==> Pushing all DVC artifacts to GCS remote ..."
        & $Dvc push
        if ($LASTEXITCODE -ne 0) { throw "dvc push failed." }

        git add $TargetDvc "params.yaml" "dvc.lock"
    }
    else {
        Write-Host "==> Pushing raw dataset to GCS remote ..."
        & $Dvc push $TargetDvc
        if ($LASTEXITCODE -ne 0) { throw "dvc push failed." }

        git add $TargetDvc "params.yaml"
    }

    git diff --cached --quiet
    if ($LASTEXITCODE -eq 0) {
        Write-Host "==> No changes detected in $TargetDvc or params.yaml."
        Write-Host "    To force a cloud retrain anyway, trigger 'Retrain Model (CT)' in GitHub Actions."
        return
    }

    Write-Host "==> Committing and pushing to GitHub ..."
    git commit -m $CommitMessage
    if ($LASTEXITCODE -ne 0) { throw "git commit failed." }

    git push
    if ($LASTEXITCODE -ne 0) { throw "git push failed." }

    Write-Host "==> Done! Check the 'Retrain Model (CT)' workflow on GitHub Actions."
}
finally {
    Pop-Location
}
