#!/usr/bin/env bash
# usage: bash run_all.sh data/YOUR_DATA.csv      (use the SYNTHETIC file only to test the code)
set -e; D=${1:-data/agii_SYNTHETIC_test_data.csv}
python3 00_check_reported_values.py > outputs/00_reported_value_check.txt
python3 02_psychometrics.py "$D"; python3 03_index_and_profiles.py "$D"; python3 04_criterion_and_groups.py outputs/scored_data.csv "$D"; python3 05_figures_from_results.py
