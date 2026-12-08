"""Join only identical RID/input and compare recorded first differing tokens."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parents[1] / "fig7"


def rows(path):
    items = [json.loads(line) for line in path.read_text().splitlines()]
    result = {r["rid"]: r for r in items}
    assert len(items) == len(result) == 64
    return result


def token(seq, i):
    return seq[i] if i < len(seq) else None


def compare(a, b):
    left, right = a["output_ids"], b["output_ids"]
    pos = next((i for i in range(max(len(left), len(right))) if token(left,i) != token(right,i)), None)
    if pos is None and a["finish_reason"] == b["finish_reason"]:
        return None
    return dict(rid=a["rid"], role=a["agent"], cached=[a["cached_tokens"], b["cached_tokens"]],
                first_0based=pos, tokens=None if pos is None else [token(left,pos),token(right,pos)],
                common_before=None if pos is None else left[:pos],
                stop=[a["finish_reason"],b["finish_reason"]])


def probe_matches(diff, conditions):
    """Match each natural arm's prefix, chosen token and cache count. Probe logits stay indirect."""
    pos = diff["first_0based"]
    if pos is None:
        return []
    matches = []
    for side in range(2):
        entries = []
        for group, q in conditions:
            if q["rid"] != diff["rid"] or q["cached_tokens"] != diff["cached"][side]:
                continue
            seq = q["output_ids"]
            if len(seq) <= pos or seq[:pos] != diff["common_before"] or seq[pos] != diff["tokens"][side]:
                continue
            # torch.topk can order tied values differently from torch.argmax.
            scores = sorted(q["top5"][pos], key=lambda p:-p[1])
            scores_map = dict(scores)
            other = diff["tokens"][1-side]
            entries.append(dict(mode=group["mode"],prime=group["primed_prefix_length"],repeat=group["repeat"],
                                top2=scores[:2],margin=scores[0][1]-scores[1][1],
                                chosen_minus_other=scores_map[seq[pos]]-scores_map[other] if other in scores_map else None))
        matches.append(entries)
    return matches


def main():
    frozen = rows(FIG / "measured-16.jsonl")
    groups = json.loads((HERE.parent / "bf16-probe/observations.json").read_text())
    conditions = [(g,q) for g in groups for q in g["rows"]]
    datasets = {"bf16-natural":FIG/"runs-8b", **{p.name:p for p in (HERE.parent/"runs").iterdir() if p.is_dir()}}
    out = {"probe_conditions":len(groups), "probe_sequences":len(conditions), "natural":{}}
    for experiment, folder in sorted(datasets.items()):
        processes = {p.parent.name:rows(p) for p in sorted(folder.glob("*/requests.jsonl"))}
        report = []
        for arm, records in processes.items():
            assert records.keys() == frozen.keys()
            assert all(r["prompt_sha256"] == frozen[k]["prompt_sha256"] for k,r in records.items())
        for left,right in combinations(processes,2):
            counts = Counter()
            diffs = []
            for rid in frozen:
                a,b = processes[left][rid],processes[right][rid]
                d = compare(a,b)
                same = a["cached_tokens"] == b["cached_tokens"]
                counts["same_boundary" if same else "different_boundary"] += 1
                if d:
                    counts["differ_at_same_boundary" if same else "differ_at_different_boundary"] += 1
                    if experiment == "bf16-natural":
                        d["separate_probe_matches"] = probe_matches(d,conditions)
                    diffs.append(d)
            report.append(dict(pair=[left,right],counts=counts,differences=diffs))
        out["natural"][experiment]=dict(processes=list(processes),pairs=report)
    (HERE/"audit.json").write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n")
    for g in out["natural"]["bf16-natural"]["pairs"]:
        print(g["pair"], g["counts"], [d["rid"] for d in g["differences"] if d["cached"][0]==d["cached"][1]])
        if g["pair"]==["02-kvflow","03-hmm"]:
            for d in g["differences"]:
                print(d["rid"],d["first_0based"],d["tokens"],d["cached"],[[e["margin"] for e in z if not e["repeat"]] for z in d["separate_probe_matches"]])


if __name__ == "__main__":
    main()
