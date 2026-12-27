#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "[setup_env] Création de l'environnement virtuel .venv..."
python3 -m venv .venv

echo "[setup_env] Installation des dépendances..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .

echo "[setup_env] Vérification rapide des tests..."
.venv/bin/pytest -q

echo ""
echo "[setup_env] Environnement prêt ! Activez-le avec :"
echo "  source .venv/bin/activate"
