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

# Provision the offline French voice and the fallback translator once.
$models = Join-Path $PSScriptRoot 'models\Kokoro-82M'
New-Item -ItemType Directory -Force -Path $models | Out-Null
$assets = @{
    'kokoro-v1.0.onnx' = '7D5DF8ECF7D4B1878015A32686053FD0EEBE2BC377234608764CC0EF3636A6C5'
    'voices-v1.0.bin' = 'BCA610B8308E8D99F32E6FE4197E7EC01679264EFED0CAC9140FE9C29F1FBF7D'
}
foreach ($name in $assets.Keys) {
    $file = Join-Path $models $name
    if (!(Test-Path -LiteralPath $file) -or (Get-FileHash $file).Hash -ne $assets[$name]) {
        $url = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/$name"
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $file
        if ((Get-FileHash $file).Hash -ne $assets[$name]) { throw "Invalid checksum for $name" }
    }
}
$argos = @"
from argostranslate import package

def english_french(pkg):
    return pkg.from_code == 'en' and pkg.to_code == 'fr'

if not any(map(english_french, package.get_installed_packages())):
    package.update_package_index()
    model = next(filter(english_french, package.get_available_packages()))
    package.install_from_path(model.download())
"@
& $python -c $argos
if ($LASTEXITCODE -ne 0) { throw 'Argos EN to FR installation failed' }
