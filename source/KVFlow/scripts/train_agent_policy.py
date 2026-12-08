"""Train a cache-independent active policy from serial, completed KVFlow shadow traces."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/sglang/srt"))
from hmm_shadow.agent_policy import AgentDistanceHMM
from hmm_shadow.trace import owner_count, read_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--clones", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--complete-workflows", type=Path,
                        help="Optional JSONL of independently known complete training workflows, "
                             'one {"roles": [...]} per line, for predicting the next workflow start.')
    args = parser.parse_args()
    if args.log.resolve() == args.model.resolve():
        parser.error("use distinct paths for log and model")
    segments, owners, digest = read_trace(args.log)
    # Requests without an agent identifier break a sequence; skipping through them
    # would turn two nonadjacent accesses into a false transition.
    sequences = []
    for segment in segments:
        run = []
        for row in segment:
            agent = row.get("agent_id")
            if isinstance(agent, str) and agent:
                run.append(agent)
            else:
                if run:
                    sequences.append(run)
                run = []
        if run:
            sequences.append(run)
    model = AgentDistanceHMM.fit(sequences, clones=args.clones, iterations=args.iterations)
    metadata = dict(training_sha256=digest, observed_instances=owner_count(segments),
                    excluded_overlap_instances=len(owners) - owner_count(segments),
                    sequences=len(sequences), observations=sum(map(len, sequences)),
                    iterations=args.iterations, clones=args.clones, agents=len(model.agents))
    if args.complete_workflows:
        from hmm_shadow.workflow_starts import estimate_end_probabilities
        if args.model.resolve() == args.complete_workflows.resolve():
            parser.error("use distinct paths for the model and complete workflow records")
        raw = args.complete_workflows.read_bytes()
        roles = [json.loads(line)["roles"] for line in raw.splitlines() if line.strip()]
        metadata.update(workflow_end_probabilities=estimate_end_probabilities(model, roles),
                        complete_workflows_sha256=hashlib.sha256(raw).hexdigest(),
                        complete_workflows=len(roles))
    args.model.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model, metadata=metadata)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
