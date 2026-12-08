"""Run /flush_cache between two native /generate requests with the same role."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import requests

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from run_active_hmm import record_policy_launch
from bench_active_hmm import make_workload


def probe_disagreeing_short_outputs(url, out):
    comparison = json.loads((out.parent / "comparison.json").read_text())
    mismatches = comparison["comparisons"]["01-kvflow/02-hmm"]["mismatches"]
    roles, _, runs = make_workload("branch", "host-pressure", 8)
    prompts = {f"{wid}-{step}": (role, ids) for wid, steps in runs
               for step, role, ids in steps}
    results = []
    for mismatch in mismatches:
        role, ids = prompts[mismatch["rid"]]
        for warm in (False, True):
            response = requests.post(url + "/flush_cache", timeout=60)
            response.raise_for_status()
            if warm:
                # One unique suffix token leaves the whole role prefix reusable.
                prime = dict(input_ids=roles[role]+[120001], agent_id=role,
                             sampling_params=dict(max_new_tokens=1, temperature=0, ignore_eos=True))
                requests.post(url + "/generate", json=prime, timeout=60).raise_for_status()
            payload = dict(input_ids=ids, agent_id=role,
                           sampling_params=dict(max_new_tokens=8, temperature=0, ignore_eos=True))
            reply = requests.post(url + "/generate", json=payload, timeout=60)
            reply.raise_for_status()
            data = reply.json()
            output = data["output_ids"]
            n = data["meta_info"]["cached_tokens"]
            assert n == (512 if warm else 0)
            results.append(dict(rid=mismatch["rid"], primed=warm, cached_tokens=n, output_ids=output,
                                matches_graph_arm=output==mismatch["output_ids"][0],
                                matches_hmm_arm=output==mismatch["output_ids"][1]))
    (out / "short-disagreements.json").write_text(json.dumps(results, indent=2) + "\n")


def run(out):
    out.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    source = ROOT / "source/KVFlow"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="1", KVFLOW_PORT=str(port),
               KVFLOW_CONTEXT="1536", KVFLOW_TOKENS="3072", KVFLOW_HOST_GIB="1",
               KVFLOW_LOG_LEVEL="info", PYTHONPATH=f"{source}/python:{source}")
    command = [str(ROOT / "scripts/serve.sh"), "Meta-Llama-3.1-8B", "kvflow"]
    with (out / "server.log").open("w") as log:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=log,
                                start_new_session=True)
        url = f"http://127.0.0.1:{port}"
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited {proc.returncode}")
                try:
                    if requests.get(url + "/get_model_info", timeout=2).ok:
                        break
                except requests.ConnectionError:
                    pass
                time.sleep(.5)
            else:
                raise RuntimeError("Server startup timeout")
            record_policy_launch(out, proc.pid, source)
            payload = dict(input_ids=[1234, 4321] * 16, agent_id="0",
                           sampling_params=dict(max_new_tokens=2, temperature=0, ignore_eos=True))
            responses = []
            for path in ["/generate", "/flush_cache", "/generate"]:
                data = requests.post(url + path, json=payload if path == "/generate" else None,
                                     timeout=60)
                data.raise_for_status()
                item = dict(path=path, status=data.status_code)
                if path == "/generate":
                    val = data.json()
                    item.update(output=val["output_ids"], cached=val["meta_info"]["cached_tokens"],
                                completion=val["meta_info"]["completion_tokens"])
                else:
                    item["body"] = data.text
                responses.append(item)
            assert responses[0]["output"] == responses[2]["output"]
            assert responses[0]["completion"] == responses[2]["completion"] == 2
            assert responses[2]["cached"] == 0
            (out / "result.json").write_text(json.dumps(responses, indent=2) + "\n")
            probe_disagreeing_short_outputs(url, out)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                pass


if __name__ == "__main__":
    run(Path(__file__).resolve().parent / "flush-native-default")
