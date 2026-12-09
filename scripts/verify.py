"""Offline verification of the project environment, checkpoints and datasets."""
import concurrent.futures
import gzip
import hashlib
from importlib import metadata, util
import json
import math
from pathlib import Path
import subprocess
import sys

from safetensors import safe_open
import torch
from transformers import AutoConfig, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


def verify_hash(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def verify_checkpoint(model):
    folder = ROOT / "models" / model["repo"].split("/")[-1]
    for spec in model["files"]:
        path = folder / spec["path"]
        if path.stat().st_size != spec["bytes"]:
            raise ValueError(f"Size mismatch: {path}")
        verify_hash(path, spec["sha256"])
    index = json.loads((folder / "model.safetensors.index.json").read_text())
    weights = index["weight_map"]
    shards = sorted(set(weights.values()))
    seen = {}
    parameters = 0
    dtypes = set()
    for shard in shards:
        with safe_open(folder / shard, framework="pt", device="cpu") as sf:
            for name in sf.keys():
                if name in seen:
                    raise ValueError(f"Duplicate tensor: {name}")
                seen[name] = shard
                tensor = sf.get_slice(name)
                parameters += math.prod(tensor.get_shape())
                dtypes.add(tensor.get_dtype())
    if seen != weights:
        raise ValueError(f"Tensor index and shard contents differ: {folder}")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    test_ids = tokenizer.encode("缓存复用 / cache reuse")
    if not test_ids or max(test_ids) >= config.vocab_size:
        raise ValueError(f"Tokenizer range: {folder}")
    return dict(repo=model["repo"], revision=model["revision"], files_verified=len(model["files"]),
                weight_shards=len(shards), weight_bytes=sum((folder / s).stat().st_size for s in shards),
                tensors=len(seen), stored_parameter_elements=parameters, dtypes=sorted(dtypes),
                architecture=config.architectures, tokenizer=config.model_type, sample_ids=test_ids)


def verify_data():
    peer = ROOT / "datasets/peer"
    public_rows = {}
    for spec in json.loads((peer / "manifest.json").read_text())["files"]:
        path = peer / spec["path"]
        verify_hash(path, spec["sha256"])
        if "rows" in spec:
            with path.open() as stream:
                rows = [json.loads(line) for line in stream if line.strip()]
            if len(rows) != spec["rows"]:
                raise ValueError(f"Record count: {path}")
            public_rows[path.name] = len(rows)
    synthetic = ROOT / "datasets/synthetic"
    profiles = {}
    for profile in json.loads((synthetic / "manifest.json").read_text()):
        path = synthetic / profile["file"]
        verify_hash(path, profile["sha256"])
        count = workflows = 0
        with gzip.open(path, "rt") as stream:
            for line in stream:
                graph = json.loads(line)
                workflows += 1
                if (len(graph["stages"]) != 10 or
                    any(len(options) != profile["branches"] for options in graph["stages"]) or
                    any(len(tokens) != profile["fixed_tokens"] for tokens in graph["agents"].values())):
                    raise ValueError(f"Invalid stage or prefix: {path}")
                for run in graph["runs"]:
                    if len(run) != 10 or any(step["agent"] not in graph["stages"][n] or
                         len(step["suffix"]) != profile["dynamic_tokens"] for n, step in enumerate(run)):
                        raise ValueError(f"Invalid invocation: {path}")
                    count += len(run)
        if (workflows, count) != (profile["workflows"], profile["requests"]):
            raise ValueError(f"Invalid total: {path}")
        profiles[profile["profile"]] = count
    return {"peer_json_records": public_rows, "synthetic_requests_per_trace": profiles}


def main():
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    models = json.loads((ROOT / "configs/models.lock.json").read_text())
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        checkpoints = list(pool.map(verify_checkpoint, models))
    gpu = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if not gpu:
        raise RuntimeError("CUDA device unavailable")
    local_fork = ROOT / "source/KVFlow/python/sglang/__init__.py"
    if Path(util.find_spec("sglang").origin).resolve() != local_fork:
        raise RuntimeError("The active SGLang module differs from the local KVFlow fork")
    native = {name: metadata.version(name) for name in ("sglang", "sgl-kernel", "flashinfer-python", "transformers")}
    for record in json.loads((ROOT / "references/manifest.json").read_text()):
        verify_hash(ROOT / "references" / record["file"], record["sha256"])
    report = dict(status="passed", python=sys.version.split()[0], torch=torch.__version__, packages=native,
                  cuda=torch.version.cuda, gpus=gpu, checkpoints=checkpoints, datasets=verify_data())
    out = ROOT / "records/assets.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(out)
    print(out)


if __name__ == "__main__":
    main()
