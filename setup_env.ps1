<#
setup_env.ps1

Automates environment creation (conda or venv) and installs dependencies.

Usage (PowerShell):
    # allow this script to run in current session
    Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
    .\setup_env.ps1

This script tries to detect conda. If found, it creates a conda env named 'sa'
with Python 3.10 and installs TensorFlow via conda-forge (recommended on Windows),
then installs the pip requirements. If conda is not available, it falls back to
creating a venv using Python 3.10 (if available on the system) and installs
requirements via pip.
#>

Write-Host "Starting environment setup..." -ForegroundColor Cyan

$condaCmd = Get-Command conda -ErrorAction SilentlyContinue
if ($condaCmd) {
    Write-Host "Conda detected at $($condaCmd.Path). Creating conda env 'sa' with Python 3.10..." -ForegroundColor Green
    conda create -n sa python=3.10 -y
    Write-Host "Activating conda env 'sa'..." -ForegroundColor Green
    conda activate sa
    Write-Host "Installing TensorFlow from conda-forge (recommended on Windows)..." -ForegroundColor Green
    conda install -c conda-forge tensorflow -y
    Write-Host "Upgrading pip and installing Python packages from requirements.txt..." -ForegroundColor Green
    python -m pip install --upgrade pip
    pip install -r .\requirements.txt
    Write-Host "Conda environment 'sa' setup is complete. Activate with: conda activate sa" -ForegroundColor Cyan
    exit 0
}

Write-Host "Conda not found. Falling back to venv workflow." -ForegroundColor Yellow

# Check for py launcher for Python 3.10
$py310 = & py -3.10 --version 2>$null
if ($LASTEXITCODE -eq 0) {
    Write-Host "Python 3.10 found via py -3.10. Creating venv at .\venv..." -ForegroundColor Green
    py -3.10 -m venv .\venv
    Write-Host "Activating venv..." -ForegroundColor Green
    .\venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r .\requirements.txt
    Write-Host "Virtualenv setup complete. Activate with: .\venv\Scripts\Activate.ps1" -ForegroundColor Cyan
    exit 0
}

Write-Host "Could not find conda or Python 3.10 (py -3.10). Please install Miniconda/Anaconda or Python 3.10 and re-run this script." -ForegroundColor Red
Write-Host "Manual steps are in README.md." -ForegroundColor Red
exit 1
