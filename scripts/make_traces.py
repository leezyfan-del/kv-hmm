"""Build deterministic KVFlow token workloads from the shapes in §4.1–4.2."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
SEED = 2025


def profiles():
    yield "smoke-4090", 1, 1, 512, 32, 8, 2
    for fixed in (4096, 8192):
        for dynamic in (32, 256):
            for branches in (1, 2):
                yield f"fig4-{fixed}-{dynamic}-b{branches}", 1, branches, fixed, dynamic, dynamic, 10
    for model, fixed, concurrency in (("qwen", 512, 20), ("qwen", 1024, 10),
                                      ("llama", 512, 128), ("llama", 1024, 64)):
        yield f"fig5-{model}-{fixed}-c{concurrency}", concurrency, 1, fixed, 256, 256, 10


def workflow(seed, wid, branches, fixed, dynamic, rounds):
    rng = random.Random(f"{seed}/{wid}/{fixed}/{dynamic}/{branches}")
    # Restrict to ordinary IDs common to all three vocabularies.
    def tokens(count):
        return [rng.randrange(256, 32000) for _ in range(count)]

    agents = {}
    stage_agents = []
    for stage in range(10):
        shared = tokens(fixed // 2) if branches == 2 else []
        choices = []
        for branch in range(branches):
            ident = str((wid * 10 + stage) * branches + branch)
            agents[ident] = shared + tokens(fixed - len(shared))
            choices.append(ident)
        stage_agents.append(choices)
    runs = [[{"agent": rng.choice(choices), "suffix": tokens(dynamic)}
             for choices in stage_agents] for _ in range(rounds)]
    return {"workflow": wid, "agents": agents, "stages": stage_agents, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/synthetic")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, parallel, branches, fixed, dynamic, output, rounds in profiles():
        path = args.output / (name + ".jsonl.gz")
        with path.open("wb") as stream, gzip.GzipFile(fileobj=stream, filename="", mode="wb",
                                                       mtime=0, compresslevel=3) as archive:
            for wid in range(parallel):
                record = workflow(args.seed, wid, branches, fixed, dynamic, rounds)
                archive.write((json.dumps(record, separators=(",", ":")) + "\n").encode())
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest.append(dict(profile=name, file=path.name, seed=args.seed, workflows=parallel,
                             stages=10, branches=branches, fixed_tokens=fixed, dynamic_tokens=dynamic,
                             new_tokens=output, rounds=rounds, requests=parallel * 10 * rounds, sha256=digest))
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Generated {len(manifest)} workloads in {args.output}")


if __name__ == "__main__":
    main()
