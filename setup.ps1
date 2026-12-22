$ErrorActionPreference = 'Stop'
foreach ($tool in 'ffmpeg', 'ffprobe') {
    $info = & $tool -version
    if ($LASTEXITCODE -ne 0) { throw "$tool failed" }
    Write-Output $info[0]
}

$venv = Join-Path $PSScriptRoot 'venv'
$python = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    & py -3.11 -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 venv creation failed' }
}

& $python -m pip install --disable-pip-version-check -r (Join-Path $PSScriptRoot 'requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed' }
& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed' }

# The qwen-tts package imports the SoX Python wrapper on Windows.
$sox = Join-Path $venv 'sox-14.4.2\sox.exe'
if (-not (Test-Path -LiteralPath $sox)) {
    $zip = Join-Path $venv 'sox-14.4.2.zip'
    try {
        Invoke-WebRequest -UseBasicParsing -Uri 'https://sourceforge.net/projects/sox/files/sox/14.4.2/sox-14.4.2-win32.zip/download' -OutFile $zip
        if ((Get-FileHash $zip).Hash -ne '8072cc147cf1a3b3713b8b97d6844bb9389e211ab9e1101e432193fad6ae6662') {
            throw 'Unexpected SoX archive checksum'
        }
        Expand-Archive -LiteralPath $zip -DestinationPath $venv -Force
    } finally {
        if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip }
    }
}
& $sox --version
if ($LASTEXITCODE -ne 0) { throw 'SoX verification failed' }

$check = @"
import sys
import torch

print('Python', sys.version.split()[0], 'PyTorch', torch.__version__, 'CUDA', torch.version.cuda)
print('torch.cuda.is_available() =', torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable')
print(torch.cuda.get_device_name(0))
x = torch.ones((32, 32), device='cuda')
if not (x @ x == 32).all().item():
    raise SystemExit('Incorrect CUDA result')
print('CUDA matrix multiplication OK')
"@
& $python -c $check
if ($LASTEXITCODE -ne 0) { throw 'CUDA verification failed' }
