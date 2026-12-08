"""Lock and run three independent GPU1 processes against the existing long 256-output trace."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
VERIFIED = HERE.parent
ROOT = VERIFIED.parents[3]
BASE = VERIFIED / 'long-b1'
GPU = 1
GPU_UUID = 'GPU-17feba9c-90d4-ef38-f190-bb8f18af47ba'
PROFILE = 'fig4-4096-256-b1'
ORDER = ['hmm-period-refresh', 'gpu', 'kvflow']
COMMITS = {'kvflow-ab-baseline':'1224da8efbd4c75ee84d20815ac171ccb25939d8',
           'kvflow-hmm-verify-repair':'470096a35f17d95c05226f8639e34b2efd27e05f'}


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock():
    for name, commit in COMMITS.items():
        cmd = ['git','-C',ROOT/'runtime'/name]
        assert subprocess.check_output(cmd+['rev-parse','HEAD'],text=True).strip() == commit
        assert not subprocess.check_output(cmd+['status','--porcelain'])
    original = {p.parent.name:sha(p) for p in sorted(BASE.glob('*/requests.jsonl'))}
    assert len(original) == 6
    ref = read(BASE/'hmm-period-refresh/spec.json')
    trace = ROOT/'datasets/synthetic'/ref['profile']['file']
    assert sha(trace) == ref['profile']['sha256']
    design = dict(order=ORDER,cohort=HERE.name,expected_outputs_per_arm=25600,device=GPU,device_uuid=GPU_UUID,
             historical_requests_sha256=original,source_gzip_sha256=sha(trace),fixed_repair_commits=COMMITS,
             reference_template_model_sha256=sha(VERIFIED.parent/'fig4/training/b1.model.json'),
             expected_gpu_slots=13920, hierarchical_host_decimal_gb=12, file_rounds=10, requests_per_arm=100,
             warmups_per_role=2, width=31, model='Meta-Llama-3.1-8B BF16', sampling='greedy, ignore EOS, max_new_tokens=256',
             main_metric='Total wall time of the ten serial 10-stage workflows; includes graph HTTP on the graph arm, excludes fixed-prefix warmup and server initialization.',
             controls='Eager, disabled overlap schedule, FlashInfer decode, Triton prefill, common GPU KV budget, backend max_running_requests=32, one HTTP generation in flight; GPU-only has no CPU hierarchy.',
             comparison='Report fresh three-way GPU-only-normalized latency, fresh matched HMM over graph; compare historical and fresh graph/HMM ratios separately. Retain both old unrefreshed output mismatches.',
             hardware_monitor='Sample physical GPU1 only via NVML from driver, approximately every second, recording actual UUID, SM and memory clocks, temperature, power, GPU use, host CPU PSI. Approximate timed window is after requests.jsonl creation and before summary.json, bounded by sampling interval.',
             output_gate='Directly compare every one of 100 request identities, ordered role, exact source prompt SHA-256, finish reason and all 256 output IDs for each pair; report discrepancies.',
             per_cell_repetitions='fresh 1 process each; combined with first cohort 2 for original/refresh-HMM and 1 for GPU-only and remaining original cells.')
    path = HERE/'design.json'
    if path.exists():
        assert read(path)==design
    else:
        write(path,design)
    return design


def run_arm(arm):
    import pynvml as nv
    path=HERE/arm
    if path.exists():
        raise FileExistsError(path)
    nv.nvmlInit()
    try:
        gpu=nv.nvmlDeviceGetHandleByIndex(GPU)
        uuid=nv.nvmlDeviceGetUUID(gpu)
        if isinstance(uuid,bytes):
            uuid=uuid.decode()
        assert uuid==GPU_UUID
        # Record the precise launcher and client code used by this process and actual commits.
        files = [VERIFIED/'run.py',VERIFIED.parent/'fig4/run.py',ROOT/'scripts/serve.sh',ROOT/'configs/rtx4090.env',Path(__file__)]
        write(HERE/f'{arm}-driver-inputs.json',dict(file_sha256={str(p):sha(p) for p in files},device_uuid=uuid))
        cmd=[sys.executable,'-u',str(VERIFIED/'run.py'),'--device',str(GPU),'--cohort',HERE.name,
             '--profile',PROFILE,'--rounds','10','--width','31','--arm',arm]
        with (HERE/f'{arm}-driver.log').open('x') as log, (HERE/f'{arm}-hardware.jsonl').open('x',buffering=1) as sample:
            worker=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
            while worker.poll() is None:
                try:
                    ut=nv.nvmlDeviceGetUtilizationRates(gpu)
                    psi=Path('/proc/pressure/cpu').read_text().splitlines()[0]
                    measured=(path/'requests.jsonl').exists() and not (path/'summary.json').exists()
                    snapshot=dict(unix_s=time.time(),uuid=uuid,sm_mhz=nv.nvmlDeviceGetClockInfo(gpu,nv.NVML_CLOCK_SM),
                                  mem_mhz=nv.nvmlDeviceGetClockInfo(gpu,nv.NVML_CLOCK_MEM),
                                  power_w=nv.nvmlDeviceGetPowerUsage(gpu)/1000,
                                  temp_c=nv.nvmlDeviceGetTemperature(gpu,nv.NVML_TEMPERATURE_GPU),
                                  gpu_util_percent=ut.gpu,mem_util_percent=ut.memory,
                                  cpu_host_psi_some=psi,approx_measured=measured)
                    sample.write(json.dumps(snapshot)+'\n')
                except nv.NVMLError as exc:
                    sample.write(json.dumps(dict(unix_s=time.time(),error=str(exc)))+'\n')
                try:
                    worker.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
            rc=worker.returncode
    finally:
        nv.nvmlShutdown()
    return rc


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true',help='Launch the three real benchmark processes after allocation.')
    opts=p.parse_args()
    lock()
    if opts.execute:
        status={}
        for arm in ORDER:
            status[arm]=run_arm(arm)
            write(HERE/'status.json',status)
            print(arm,status[arm],flush=True)
        sys.exit(0 if all(code==0 for code in status.values()) else 1)
