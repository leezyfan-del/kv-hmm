"""Three-stage Qwen2.5-32B service for 16 concurrent reconstructed PEER workflows."""
from contextlib import contextmanager
import argparse
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import workflows as wf

ROOT = wf.ROOT
MODEL = ROOT / "models/Qwen2.5-32B"
BASELINE = ROOT / "runtime/kvflow-ab-baseline"
DELIVERY = ROOT / "runtime/kvflow-hmm-pp3-multi"
CHECKOUTS = {BASELINE: "1224da8efbd4c75ee84d20815ac171ccb25939d8",
             DELIVERY: "e66c0b4e98eea51714d58c8889787671864856a6"}
CONTEXT, SLOTS, HOST = 1536, 10240, 8
sys.path.insert(0, str(ROOT/"scripts"))
from run_active_hmm import record_policy_launch


@contextmanager
def service(arm, out, trained, candidate, revision):
    tree = candidate if arm == "hmm" else BASELINE
    expected_revision = revision if arm == "hmm" else CHECKOUTS[BASELINE]
    assert subprocess.check_output(["git","-C",tree,"rev-parse","HEAD"],text=True).strip()==expected_revision
    assert not subprocess.check_output(["git","-C",tree,"status","--porcelain"])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2", PYTHONPATH=f"{tree}/python:{tree}",
               KVFLOW_PORT=str(port), KVFLOW_TOKENS=str(SLOTS), KVFLOW_CONTEXT=str(CONTEXT),
               KVFLOW_HOST_GIB=str(HOST), KVFLOW_LOG_LEVEL="info",TOKENIZERS_PARALLELISM="false")
    command = [str(ROOT/"scripts/serve.sh"),"Qwen2.5-32B","gpu" if arm=="gpu" else "kvflow",
               "--max-running-requests","16","--max-micro-batch-size","6","--page-size","1",
               "--watchdog-timeout","90","--dist-timeout","120","--decode-log-interval","1"]
    if arm == "hmm":
        command += ["--hmm-cache-model",str(trained),"--hmm-cache-prefix-lookahead","--hmm-cache-pp-sync"]
    wf.old.dump(out/"spec.json", dict(backend=expected_revision, arm=arm, model="Qwen2.5-32B", pp_layers=[21,22,21],
                                      device_tokens_per_stage=SLOTS, host_decimal_gb_per_stage=0 if arm=="gpu" else HOST,
                                      command=command, role_hmm_sha256=wf.old.digest(trained.read_bytes()) if arm=="hmm" else None))
    url=f"http://127.0.0.1:{port}"
    with (out/"server.log").open("x") as log, wf.old.client() as http:
        proc=subprocess.Popen(command,env=env,cwd=ROOT,stdout=log,stderr=log,start_new_session=True)
        try:
            deadline=time.monotonic()+300
            while time.monotonic()<deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Service exited with {proc.returncode} in {out}")
                try:
                    reply=http.get(url+"/get_server_info",timeout=3)
                    if reply.ok:
                        break
                except OSError:
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError(f"Three-stage service startup timed out in {out}")
            cfg=reply.json()
            wf.old.dump(out/"server-config.json",cfg)
            record_policy_launch(out,proc.pid,tree)
            assert (cfg["pp_size"],cfg["tp_size"],cfg["dtype"],cfg["max_running_requests"],cfg["max_micro_batch_size"])==(3,1,"bfloat16",16,6)
            assert cfg["model_path"]==str(MODEL) and cfg["enable_hierarchical_cache"]==(arm!="gpu")
            assert cfg["disable_cuda_graph"] and cfg["disable_overlap_schedule"] and cfg["decode_attention_backend"]=="flashinfer"
            assert not cfg.get("verified_repeat_tokens",0)
            if arm!="gpu":
                assert cfg["hicache_size"]==HOST and cfg["enable_holding"]
            bootstrap=http.post(url+"/generate",json=dict(input_ids=[31997,31999],agent_id="bootstrap",
                                sampling_params=dict(max_new_tokens=1,temperature=0)),timeout=90)
            bootstrap.raise_for_status()
            assert bootstrap.json()["meta_info"]["completion_tokens"]==1
            startup=(out/"server.log").read_text(errors="replace")
            allocated=[int(n) for n in re.findall(r"KV Cache is allocated\. #tokens: (\d+)",startup)]
            assert allocated==[SLOTS]*3
            yield url
            reply=http.get(url+"/get_server_info",timeout=60)
            reply.raise_for_status()
            wf.old.dump(out/"internal-after.json",reply.json()["internal_states"])
        finally:
            try:
                os.killpg(proc.pid,signal.SIGTERM)
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                pass


def main():
    import bench
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=wf.HERE/"qwen16-runs")
    parser.add_argument("--candidate-source", type=Path, default=DELIVERY)
    parser.add_argument("--candidate-revision", default=CHECKOUTS[DELIVERY])
    modes = ("calibrate","capture","gpu","kvflow","hmm-role","natural-hmm")
    parser.add_argument("--order", nargs="+", choices=modes, default=list(modes))
    args=parser.parse_args()
    out=args.out.resolve()
    # Rendering and loading the immutable templates comes before allocating three devices.
    wf.read_templates()
    for mode in args.order:
        if (out/mode).exists():
            raise FileExistsError(out/mode)
        logs=out/"servers"/mode
        logs.mkdir(parents=True,exist_ok=False)
        with service(bench.POLICIES[mode],logs,out/"agent-hmm.json",args.candidate_source.resolve(),args.candidate_revision) as url:
            bench.run(SimpleNamespace(mode=mode,out=out,device=0,lanes=16,model_dir=MODEL,url=url,
                                      server_log=logs/"server.log",context=CONTEXT,output_cap=64,host_lookahead=False))
        if mode!="calibrate":
            bench.report(out)


if __name__ == "__main__":
    main()
