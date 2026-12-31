# Train the TinyStories model on an NVIDIA GPU under Windows, then export it
# for the web page. Run from anywhere:
#
#   powershell -ExecutionPolicy Bypass -File scripts\train_4060.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\train_4060.ps1 -MaxMB 500 -Steps 5000
#
# Safe to re-run: finished steps are skipped and training resumes from the
# last checkpoint.

param(
    [double]$MaxMB = 0,           # download only this much of TinyStories (0 = all, about 2.2 GB)
    [int]$Steps = 0,              # override the step count in the config
    [string]$Config = "configs/rtx4060.json",
    [string]$Cuda = "cu128",      # PyTorch wheel index, see https://pytorch.org/get-started/locally/
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

function Invoke-Step([string]$Title, [scriptblock]$Block) {
    Write-Host "`n== $Title" -ForegroundColor Cyan
    $global:LASTEXITCODE = 0
    & $Block
    if ($LASTEXITCODE -ne 0) { throw "$Title failed (exit code $LASTEXITCODE)" }
}

$py = ".venv\Scripts\python.exe"

if (-not $SkipInstall) {
    if (-not (Test-Path $py)) {
        Invoke-Step "Creating .venv" {
            if (Get-Command py -ErrorAction SilentlyContinue) { py -3 -m venv .venv } else { python -m venv .venv }
        }
    }
    Invoke-Step "Updating pip" { & $py -m pip install --upgrade pip }
    Invoke-Step "Installing PyTorch ($Cuda)" {
        & $py -m pip install torch --index-url "https://download.pytorch.org/whl/$Cuda"
    }
    Invoke-Step "Installing glassbox" { & $py -m pip install -e . }
}

Invoke-Step "Checking the GPU" {
    & $py -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see a CUDA GPU'; print(torch.__version__, torch.cuda.get_device_name(0))"
}

$dataArgs = @()
if ($MaxMB -gt 0) { $dataArgs += @("--max-mb", "$MaxMB") }
Invoke-Step "Downloading TinyStories" { & $py scripts/get_tinystories.py @dataArgs }

$trainArgs = @($Config)
if ($Steps -gt 0) { $trainArgs += @("--steps", "$Steps") }
Invoke-Step "Training (the first run also tokenizes the data, a few minutes)" { & $py -m glassbox.train @trainArgs }

$name = (Get-Content $Config -Raw | ConvertFrom-Json).name
Invoke-Step "Exporting to web/public/models/$name.gbx" {
    & $py -m glassbox.export "runs/$name/model.pt" "web/public/models/$name.gbx"
}
New-Item -ItemType Directory -Force "web/public/results" | Out-Null
Invoke-Step "Running the analysis" {
    & $py -m glassbox.analyze "runs/$name/model.pt" --out "web/public/results/$name.json"
}

Write-Host "`nDone. Model: web/public/models/$name.gbx  Results: web/public/results/$name.json" -ForegroundColor Green
