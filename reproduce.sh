#!/usr/bin/env bash
# Offline audit of the clean source tree. No simulator or checkpoint access.
set -euo pipefail
cd "$(dirname "$0")"
python3 -IBS scripts/reproduce_scores.py --report docs/paper/AirDive-TR-sources.zip
(cd results && sha256sum --quiet --check SHA256SUMS)
python3 -IBS results/development-logs/check.py
python3 -IBS results/robodojo-snapshot/check.py
python3 -IBS scripts/joint_rerun.py
python3 -IBS reproduction/check.py --tex reproduction/AirDive_ICML2027.tex --csv table1
python3 -BS -m scripts.fetch_models ranker dojo vision plus --output ./weights --plan
echo 'Offline checks passed. No new simulator outcomes were generated.'
