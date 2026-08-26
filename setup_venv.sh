#!/usr/bin/env bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
echo "Activated .venv and installed requirements. To activate later: source .venv/bin/activate"
