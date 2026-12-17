#!/usr/bin/env bash
set -e
python scripts/01_prepare_data.py
python scripts/02_cross_validation.py
python scripts/03_external_validation_and_figures.py
