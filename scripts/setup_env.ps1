$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

Write-Host "[setup_env] Création de l'environnement virtuel .venv..."
python -m venv .venv

Write-Host "[setup_env] Installation des dépendances (avec OpenCV GUI pour Windows)..."
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install "setuptools>=68.0" "numpy>=1.24" "opencv-python>=4.8" "scipy>=1.10" "PyYAML>=6.0" "pytest>=7.4"
.\.venv\Scripts\pip.exe install --no-build-isolation --no-deps -e .

Write-Host "[setup_env] Vérification rapide des tests..."
.\.venv\Scripts\pytest.exe -q

Write-Host ""
Write-Host "[setup_env] Environnement prêt ! Activez-le sous PowerShell avec :"
Write-Host "  .\.venv\Scripts\Activate.ps1"
