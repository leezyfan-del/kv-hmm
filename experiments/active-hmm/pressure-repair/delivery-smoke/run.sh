#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp/KVFlow-NeurIPS2025
source environment/runtime.sh
trial=experiments/active-hmm/pressure-repair
python "$trial/host-lookahead/driver.py" run --device 1 --root "$trial/delivery-smoke" --order hmm --start 1 \
    --candidate-source runtime/kvflow-hmm-confirmed --model experiments/active-hmm/active-agent.json \
    --candidate-flag=--hmm-cache-prefix-lookahead --candidate-flag=--hmm-cache-host-lookahead \
    --profile fig4-4096-32-b2 --host-gib 6 --instances 8 --cohort heldout-host-pressure --log-level info
python "$trial/delivery-smoke/check.py"
