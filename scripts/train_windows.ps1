# Stage 4a on a Windows laptop with an NVIDIA GPU.
# One command from the repo root:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\train_windows.ps1
# A 2021 NVIDIA driver cannot run the cu124 wheel. Update the driver first.
# The script refuses a CPU build of PyTorch and does not train without CUDA.

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Fail([string]$Message) {
    Write-Host $Message -ForegroundColor Red
    exit 1
}

function Run-Python([string[]]$PyArgs) {
    & $script:Python -u @PyArgs
    if ($LASTEXITCODE -ne 0) {
        Fail "python exited with code $LASTEXITCODE`: $($PyArgs -join ' ')"
    }
}

Write-Host "InkNotes stage 4a, repo $Root"

$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $smi) {
    Fail "nvidia-smi is not on PATH. Install a current NVIDIA driver for the GeForce RTX 3050 Laptop GPU, then run this script again."
}
& nvidia-smi
if ($LASTEXITCODE -ne 0) {
    Fail "nvidia-smi failed. Update the NVIDIA driver, then run this script again."
}

$Launcher = $null
foreach ($name in @("py", "python")) {
    $cmd = Get-Command $name -ErrorAction SilentlyContinue
    if ($cmd) { $Launcher = $cmd.Source; break }
}
if (-not $Launcher) {
    Fail "Python 3 is not installed. Install Python 3.11 or 3.12 from python.org and run this script again."
}

$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating .venv"
    if ((Split-Path -Leaf $Launcher) -eq "py.exe") {
        & $Launcher -3 -m venv (Join-Path $Root ".venv")
    } else {
        & $Launcher -m venv (Join-Path $Root ".venv")
    }
    if ($LASTEXITCODE -ne 0) { Fail "Could not create .venv" }
}
$script:Python = $VenvPython

Write-Host "Installing PyTorch CUDA wheel (cu124, then cu121 if cu124 is unavailable)"
& $script:Python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Fail "pip upgrade failed" }

& $script:Python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
if ($LASTEXITCODE -ne 0) {
    Write-Host "cu124 wheel failed, trying cu121"
    & $script:Python -m pip install torch --index-url https://download.pytorch.org/whl/cu121
    if ($LASTEXITCODE -ne 0) { Fail "Could not install a CUDA build of PyTorch (tried cu124 and cu121)." }
}
& $script:Python -m pip install pillow numpy pyarrow opencv-python-headless
if ($LASTEXITCODE -ne 0) { Fail "Could not install pillow, numpy, pyarrow, or opencv." }

$CudaCheck = @"
import sys
import torch
print('torch', torch.__version__)
print('torch.version.cuda', torch.version.cuda)
if '+cpu' in torch.__version__ or not torch.version.cuda:
    sys.exit('This is a CPU build of PyTorch. The script must install the cu124 or cu121 wheel, not the default CPU package.')
if not torch.cuda.is_available():
    sys.exit('torch.cuda.is_available() is False. A 2021 NVIDIA driver cannot load a CUDA 12 wheel. Install the current driver for the RTX 3050 Laptop GPU, then run this script again.')
name = torch.cuda.get_device_name(0)
gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f'GPU: {name}, {gb:.1f} GB')
"@
& $script:Python -c $CudaCheck
if ($LASTEXITCODE -ne 0) { Fail "CUDA check failed. Training was not started." }

$Ckpt = Join-Path $Root "checkpoints"
New-Item -ItemType Directory -Force -Path $Ckpt | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Ckpt "logs") | Out-Null
$Stage4 = Join-Path $Ckpt "staff_crnn_stage4.pt"
$Step = Join-Path $Ckpt "staff_crnn_stage4_step.pt"
$Stage3 = Join-Path $Ckpt "staff_crnn.pt"
$Stage3Started = Join-Path $Ckpt "stage3-started.json"
$Stage3Done = Join-Path $Ckpt "stage3-done.json"
$NeedStage3 = $false
if ((Test-Path $Stage4) -or (Test-Path $Step)) {
    Write-Host "Resuming the latest stage-4a checkpoint in checkpoints\"
} elseif ((Test-Path $Stage3) -and -not (Test-Path $Stage3Started)) {
    Write-Host "Starting stage 4a from checkpoints\staff_crnn.pt (best stage-3 validation weights; the file does not store an epoch index)."
} else {
    $NeedStage3 = $true
    Write-Host "No finished stage-3 weights. This computer will download PrIMuS and train stage 3, then stage 4a."
}

$env:PYTHONUNBUFFERED = "1"
$env:INKNOTES_REQUIRE_CUDA = "1"
$env:INKNOTES_ALLOW_CPU = "0"
$env:INKNOTES_AMP = "1"
$env:INKNOTES_MINI = "0"
$env:INKNOTES_EPOCHS = "12"
$env:INKNOTES_FETCH = "1"
$env:INKNOTES_MUSICORPUS = "1"
$env:INKNOTES_SYNTH = "240"
$env:INKNOTES_SAVE_EVERY = "100"
$env:INKNOTES_STAGE4_SRC = Join-Path $Root "data\raw\stage4"
$env:INKNOTES_STAGE4_DATA = Join-Path $Root "data\raw\stage4\prepared"
$env:INKNOTES_STAGE4_OUT = $Ckpt
$env:INKNOTES_STAGE3 = $Stage3
$env:INKNOTES_HEARTBEAT = Join-Path $Ckpt "progress.json"
$env:INKNOTES_LOG = Join-Path $Ckpt "logs\stage4-train.log"
# Batch, accumulation, and width budget are chosen from GPU memory.
# A 4 GB card uses microbatch 4, accumulation 4, and a width budget of 8192.

Write-Host "Log: $($env:INKNOTES_LOG)"
Write-Host "Heartbeat: $($env:INKNOTES_HEARTBEAT)"

if ($NeedStage3) {
    Set-Content -Path $Stage3Started -Value '{"phase":"stage3"}' -Encoding ascii
    Run-Python @("staff_reader.py", "fetch", "--corpus", "primus")
    Run-Python @("staff_reader.py", "train", "--full", "--epochs", "25", "--resume")
    Set-Content -Path $Stage3Done -Value '{"phase":"stage3","epochs":25}' -Encoding ascii
    Remove-Item $Stage3Started
    Write-Host "Stage 3 finished. Weights: $Stage3"
}

Run-Python @("stage4_convert.py", "fetch-musicorpus")

$Summary = Join-Path $Root "data\raw\stage4\prepared\summary.json"
$Ready = $false
if (Test-Path $Summary) {
    $Check = @"
import json
import sys
from pathlib import Path
data = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
train = data.get('by_corpus', {}).get('musicorpus', {}).get('train', 0)
print('yes' if train > 1000 else 'no')
"@
    $Ready = (& $script:Python -c $Check $Summary).Trim() -eq "yes"
}
if ($Ready) {
    Write-Host "Prepared samples already include MusiCorpus. Delete data\raw\stage4\prepared\summary.json to rebuild."
} else {
    Run-Python @("stage4_convert.py", "prepare")
}

Run-Python @("stage4_train.py", "cache")
Run-Python @("stage4_train.py", "train")
Run-Python @("stage4_train.py", "eval")

Write-Host "Done. Metrics: $(Join-Path $Ckpt 'metrics.json')"
