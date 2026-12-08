#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp/KVFlow-NeurIPS2025
source environment/runtime.sh
tree=runtime/kvflow-pressure-fix
trial=experiments/active-hmm/pressure-repair
base_sha=$(cat "$trial/baseline.revision")
candidate_sha=$(cat "$trial/candidate.revision")
common=(--device 1 --root "$trial/abba" --candidate-source "$tree" --baseline-source "$tree"
        --model experiments/active-hmm/active-agent.json --candidate-flag=--hmm-cache-prefix-lookahead
        --profile branch --host-gib 1 --instances 8 --cohort host-pressure --log-level info)
for entry in "1 kvflow $base_sha" "2 hmm $candidate_sha" "3 hmm $candidate_sha" "4 kvflow $base_sha"; do
    read -r start arm revision <<< "$entry"
    git -C "$tree" checkout --quiet --detach "$revision"
    python scripts/run_active_hmm.py run "${common[@]}" --order "$arm" --start "$start"
done
