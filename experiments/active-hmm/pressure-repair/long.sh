#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp/KVFlow-NeurIPS2025
source environment/runtime.sh
tree=runtime/kvflow-pressure-fix
trial=experiments/active-hmm/pressure-repair
base_sha=$(cat "$trial/baseline.revision")
candidate_sha=$(cat "$trial/candidate.revision")
common=(--device 1 --root "$trial/long-6gb" --candidate-source "$tree" --baseline-source "$tree"
        --model experiments/active-hmm/active-agent.json --candidate-flag=--hmm-cache-prefix-lookahead
        --profile fig4-4096-32-b2 --host-gib 6 --instances 8 --cohort heldout-host-pressure --log-level info)
for entry in "$@"; do
    read -r start arm <<< "$entry"
    if [[ $arm = kvflow ]]; then revision=$base_sha; else revision=$candidate_sha; fi
    git -C "$tree" checkout --quiet --detach "$revision"
    python scripts/run_active_hmm.py run "${common[@]}" --order "$arm" --start "$start"
done
