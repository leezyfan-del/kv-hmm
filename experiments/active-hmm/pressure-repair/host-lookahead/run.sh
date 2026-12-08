#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp/KVFlow-NeurIPS2025
source environment/runtime.sh
tree=runtime/kvflow-hmm-host
root=experiments/active-hmm/pressure-repair/host-lookahead/trials
for entry in "$@"; do
    read -r start enabled <<< "$entry"
    flags=(--candidate-flag=--hmm-cache-prefix-lookahead)
    if [[ $enabled = on ]]; then flags+=(--candidate-flag=--hmm-cache-host-lookahead); fi
    test "$enabled" = off || test "$enabled" = on
    python experiments/active-hmm/pressure-repair/host-lookahead/driver.py run --device 1 --root "$root" --order hmm --start "$start" \
        --candidate-source "$tree" --model experiments/active-hmm/active-agent.json \
        "${flags[@]}" --profile fig4-4096-32-b2 --host-gib 6 --instances 8 \
        --cohort heldout-host-pressure --log-level info
    dir=$(printf '%02d-hmm' "$start")
    mv "$root/$dir" "$root/$dir-$enabled"
done
python experiments/active-hmm/pressure-repair/host-lookahead/compare.py
