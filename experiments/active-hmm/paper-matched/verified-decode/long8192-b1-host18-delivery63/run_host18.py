"""Preregister, launch, or audit the 18 GB host sensitivity run on GPU 2."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
PROJECT = next(p for p in HERE.parents if (p / "scripts/serve.sh").is_file())
GPU_REFERENCE = PARENT / "long8192-b1-delivery63/gpu"
ORDER = ("kvflow", "hmm-adaptive-refresh", "kvflow-adaptive-refresh")
REVISION = "c97fc50b9fa01a24f488b80db6ca5bd957a4d84c"
ORIGINAL = "1224da8efbd4c75ee84d20815ac171ccb25939d8"
PROFILE = "fig4-8192-256-b1"
TRACE_SHA = "963142d592536ea580d7cc07c02aad78f766708864717868a5c2f8abe2828bd4"
HMM_SHA = "cc43628969cdb13bca5f5fab35d6ee663e724a307ab56dff58e971df1a934cd4"
sys.path.insert(0, str(PARENT))
from report import summarize


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def command(arm):
    return [sys.executable, "-u", str(PARENT / "run.py"), "--device", "2", "--profile", PROFILE,
            "--cohort", HERE.name, "--rounds", "10", "--width", "63", "--host-gb", "18",
            "--admission", "32", "--candidate-source", str(PROJECT / "runtime/kvflow-hmm-delivery"),
            "--candidate-revision", REVISION, "--arm", arm]


def check_inputs():
    assert sha(PROJECT / f"datasets/synthetic/{PROFILE}.jsonl.gz") == TRACE_SHA
    assert sha(PARENT.parent / "fig4/training/b1.model.json") == HMM_SHA
    for name, expected in (("kvflow-hmm-delivery", REVISION), ("kvflow-ab-baseline", ORIGINAL)):
        tree = PROJECT / "runtime" / name
        assert subprocess.check_output(["git", "-C", tree, "rev-parse", "HEAD"], text=True).strip() == expected
        assert not subprocess.check_output(["git", "-C", tree, "status", "--porcelain"])


def preregister():
    check_inputs()
    design = dict(profile=PROFILE, revision=REVISION, pristine=ORIGINAL, trace_gz_sha256=TRACE_SHA,
                  hmm_model_sha256=HMM_SHA, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  actual_arm_order=ORDER, reused_gpu_only=str(GPU_REFERENCE.relative_to(PARENT)),
                  note="Sensitivity experiment motivated by the 15 GB original KVFlow failure on request 100. A single 10-round series per arm.",
                  host_decimal_gb_per_hierarchical_arm=18, device_slots=26208, physical_gpu=2,
                  full_retention_target=133020, device_admission=32, verification_width=63,
                  stop_length=256, workflows_per_series=10, serial_requests_per_workflow=10,
                  commands={arm:command(arm) for arm in ORDER},
                  parity_gate="Only report a speedup for a pair with 100 full token sequences, all RID/input digests and complete stop reasons identical.")
    with (HERE / "design.json").open("x") as f:
        json.dump(design, f, indent=2)
        f.write("\n")


def lock_reference():
    files = ["spec.json", "launch.json", "server-config.json", "requests.jsonl", "summary.json", "internal-after.json", "server.log"]
    spec = read(GPU_REFERENCE / "spec.json")
    cfg = read(GPU_REFERENCE / "server-config.json")
    old = read(GPU_REFERENCE / "summary.json")
    launch = read(GPU_REFERENCE / "launch.json")
    assert (spec["device"], spec["gpu_slots"], spec["host_gb"], spec["profile"]["sha256"]) == (2, 26208, 0, TRACE_SHA)
    assert launch["source_commit"] == ORIGINAL and launch["environment"]["CUDA_VISIBLE_DEVICES"] == "2"
    assert (cfg["max_running_requests"],cfg["max_total_tokens"],cfg["context_length"]) == (32,26208,8736)
    assert not cfg["enable_hierarchical_cache"] and cfg["disable_cuda_graph"] and cfg["disable_overlap_schedule"]
    assert cfg["dtype"] == "bfloat16" and Path(cfg["model_path"]).resolve() == PROJECT / "models/Meta-Llama-3.1-8B"
    assert old["requests"] == 100 and old["generated_tokens"] == 25600
    lock = dict(source=os.path.relpath(GPU_REFERENCE, HERE), reused=True,
                files_sha256={f:sha(GPU_REFERENCE/f) for f in files})
    target = HERE / "gpu-reference.json"
    if target.exists():
        assert read(target) == lock
    else:
        write(target, lock)
    link = HERE / "gpu"
    if link.is_symlink():
        assert link.resolve() == GPU_REFERENCE.resolve()
    else:
        link.symlink_to(lock["source"], target_is_directory=True)


def record_failure(arm, returncode):
    folder = HERE / arm
    log = (folder / "server.log").read_text(errors="replace")
    warm = 20
    successes = len(re.findall(r'POST /generate HTTP/1.1" 200 OK', log))
    output = folder / "requests.jsonl"
    rows = [json.loads(l) for l in output.read_text().splitlines()] if output.exists() else []
    marker = dict(arm=arm, status="failed", returncode=returncode, total_generation_http_200=successes,
                  real_completed_http_200=max(0, successes - warm), durable_full_output_records=len(rows),
                  terminal_errors=[line for line in log.splitlines() if "Error:" in line][-5:],
                  raw_log_sha256=sha(folder / "server.log"))
    write(folder / "failure.json", marker)


def audit():
    check_inputs()
    lock_reference()
    summarize(HERE.name)
    report = read(HERE / "report.json")
    completed = report["arms"]
    failure = {}
    for arm in ORDER:
        if (HERE / arm / "failure.json").exists():
            failure[arm] = read(HERE / arm / "failure.json")
            continue
        if arm not in completed:
            continue
        folder = HERE / arm
        cfg = read(folder / "server-config.json")
        log = (folder / "server.log").read_text(errors="replace")
        assert read(folder / "spec.json")["host_gb"] == cfg["hicache_size"] == 18
        assert re.findall(r"device size: (\d+), host size: (\d+)", log) == [("26208", "137329")]
        assert "Traceback (most recent call last)" not in log
        assert read(folder/"launch.json")["environment"]["CUDA_VISIBLE_DEVICES"] == "2"
        assert cfg["enable_holding"] and not cfg["disable_prefetch"]
        assert completed[arm]["backend"] == (ORIGINAL if arm == "kvflow" else REVISION)
        assert read(folder / "summary.json")["graph_updates"] == (0 if arm.startswith("hmm") else 100)
        if arm != "kvflow":
            assert cfg["verified_repeat_refresh"] and cfg["verified_repeat_tokens"] == 63
            assert cfg["verified_repeat_gate"] == "adaptive"
            assert completed[arm]["verified_decode"]["extra_tokens"] > 0
    pairs = report["pairwise"]
    def ratio(base, candidate):
        pair = pairs.get("/".join(sorted([base, candidate])))
        if not pair or pair["exact"] != 100 or pair["same_positions"] != 25600:
            return None
        return completed[base]["series_s"] / completed[candidate]["series_s"]
    result = dict(reused_gpu_only=read(HERE/"gpu-reference.json"), completed_arms=list(completed),
                  failures=failure, missing=[a for a in ORDER if a not in completed and a not in failure],
                  gpu_over_hmm=ratio("gpu","hmm-adaptive-refresh"), original_over_hmm=ratio("kvflow","hmm-adaptive-refresh"),
                  same_decoder_graph_over_hmm=ratio("kvflow-adaptive-refresh","hmm-adaptive-refresh"))
    write(HERE/"audit.json", result)
    if not result["missing"]:
        lines=["# 长前缀单分支的 18 GB host 对照","",
               "RTX 4090 GPU2、Llama-3.1-8B BF16，每条请求含 8,192 固定、256 动态和 256 个输出 token。各分层臂各尝试一次独立十轮系列，共 100 个真实请求，设备池统一 26,208 个槽，host 池 137,329 个槽，服务准入 32。GPU-only 来自同卡同配置上一轮完整记录，未使用 host 池。","",
               "| 配置 | 十轮总秒 | 首轮秒 | 后九轮均值秒 | GPU-only/本臂 | 原版/本臂 |",
               "|---|---:|---:|---:|---:|---:|"]
        for arm in ("gpu",*ORDER):
            trial=completed.get(arm)
            if trial is None:
                lines.append(f"| {arm} | 未完成 | — | — | — | — |")
                continue
            norm=[]
            for base in ("gpu","kvflow"):
                v=1. if arm==base else ratio(base,arm)
                norm.append(f"{v:.3f}×" if v is not None else "—")
            total=trial["series_s"];rounds=trial["round_s"]
            lines.append(f"| {arm} | {total:.3f} | {rounds[0]:.3f} | {sum(rounds[1:])/9:.3f} | {norm[0]} | {norm[1]} |")
        exact=sum(x["exact"]==100 and x["same_positions"]==25600 for x in pairs.values())
        lines+=["",f"完成臂间共有 {exact}/{len(pairs)} 对达到输入、100 个完整输出序列及停止原因一致。"]
        shared=result["same_decoder_graph_over_hmm"]
        if shared is not None:
            lines.append(f"使用相同验证解码器的有图耗时 / 无图 HMM 耗时为 {shared:.3f}×。")
        lines+=["","[逐请求输出差异与全部逐轮计时](report.json) · [预登记](design.json) · [复用 GPU-only 的逐文件 SHA](gpu-reference.json) · [15 GB 独立组](../long8192-b1-delivery63/RESULT.md)"]
        (HERE/"RESULT.md").write_text("\n".join(lines)+"\n")


def measure():
    check_inputs()
    assert tuple(read(HERE / "design.json")["actual_arm_order"]) == ORDER
    lock_reference()
    env = dict(os.environ, NO_PROXY="127.0.0.1,localhost")
    for arm in ORDER:
        if (HERE / arm).exists():
            raise FileExistsError(HERE / arm)
        with (HERE / f"{arm}.controller.log").open("x") as log:
            verdict = subprocess.run(command(arm), env=env, stdout=log, stderr=subprocess.STDOUT)
        if verdict.returncode:
            record_failure(arm, verdict.returncode)
        audit()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preregister","lock-reference","run","audit"])
    args=parser.parse_args()
    {"preregister":preregister,"lock-reference":lock_reference,"run":measure,"audit":audit}[args.action]()
