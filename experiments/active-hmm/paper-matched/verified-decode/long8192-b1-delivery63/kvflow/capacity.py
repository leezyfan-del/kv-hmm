"""Count distinct KV positions from the frozen trace, independent of cache eviction decisions."""
import gzip
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT = next(p for p in HERE.parents if (p / "scripts/serve.sh").is_file())


def main():
    source = PROJECT / "datasets/synthetic/fig4-8192-256-b1.jsonl.gz"
    workload = json.loads(gzip.decompress(source.read_bytes()))
    roles = workload["agents"]
    # Unique first tokens make the fixed role paths disjoint.
    assert len(roles) == len({ids[0] for ids in roles.values()}) == 10
    warm = sum(map(len, roles.values()))
    assert warm == 81920
    suffix_first = {r: set() for r in roles}
    total = warm
    by_request = []
    for round_steps in workload["runs"]:
        for step in round_steps:
            role, suffix = step["agent"], step["suffix"]
            # If two paths shared a dynamic token, this count would overstate the footprint.
            assert suffix[0] not in suffix_first[role]
            suffix_first[role].add(suffix[0])
            # Native cache_finished_req retains the complete input plus the first 255 outputs.
            total += len(suffix) + 256 - 1
            by_request.append(total)
    assert by_request[-1] == 133020
    bytes_per_slot = 2 * 32 * 8 * 128 * 2  # K and V, layers, KV heads, head dim, BF16 bytes
    model = json.loads((PROJECT / "models/Meta-Llama-3.1-8B/config.json").read_text())
    assert (model["num_hidden_layers"],model["num_key_value_heads"],model["hidden_size"]//model["num_attention_heads"]) == (32,8,128)
    slots15, slots18 = (gb * 10**9 // bytes_per_slot for gb in (15, 18))
    assert slots15 == 114440 and slots18 == 137329
    result = dict(warm_slots=warm, full_retention_slots_after_each_success=by_request,
                  kv_slot_bytes=bytes_per_slot, minimum_decimal_bytes=total*bytes_per_slot,
                  budget_15gb_slots=slots15, budget_18gb_slots=slots18,
                  first_full_retention_over_15gb=next(i for i,v in enumerate(by_request,1) if v>slots15),
                  scope="Reachable unique KV entries assuming all are retained once. Heap occupancy, transient transfers, locks and a previously detached node are not observed by this calculation.")
    (HERE / "capacity.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
