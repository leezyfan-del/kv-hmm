"""Run the stock-graph first admission-8 follow-up on the independently frozen model."""
import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import threading
import time
import traceback
import subprocess

import run
import report

HERE=Path(__file__).resolve().parent


def write(path, content):
    path.write_text(json.dumps(content,indent=2)+'\n')


def resources(device,path,stop):
    with path.open('x',buffering=1) as fh:
        while not stop.is_set():
            gpu=subprocess.check_output(['nvidia-smi','-i',str(device),
                 '--query-gpu=memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True)
            mem,busy,temp=map(int,gpu.strip().split(','))
            memstat=dict(s.split(':',1) for s in Path('/proc/meminfo').read_text().splitlines())
            fh.write(json.dumps(dict(t=time.time(),gpu_used_mib=mem,gpu_util_pct=busy,gpu_temp_c=temp,
                cgroup_memory_current=int(Path('/sys/fs/cgroup/memory.current').read_text()),
                cgroup_limit=int(Path('/sys/fs/cgroup/memory.max').read_text()),
                host_available_kib=int(memstat['MemAvailable'].split()[0])))+'\n')
            stop.wait(12)


def record_failure(out,arm,exception=None):
    p=out/arm
    native=(p/'server.log').read_text(errors='replace')
    count=lambda f: sum(1 for _ in (p/f).open()) if (p/f).exists() else 0
    where=native.find('Prefill out of memory.')
    retract=re.search(r'AssertionError: No space left for only one request, self.token_to_kv_pool_allocator.available_size\(\)=(\d+)',native)
    classification=('prefill device KV allocation' if where>=0 else 'decode retraction exhausted device KV' if retract else 'unclassified')
    if exception is None:exception=traceback.format_exc()
    dump=native[max(0,where-3000):where+16000] if where>=0 else native[-24000:]
    (p/'failure-excerpt.log').write_text(dump)
    slots=re.search(r'Available tokens: (\d+) \(available_size=(\d+) \+ evictable_size=(\d+)\)',dump)
    capacity=re.search(r'device size: (\d+), host size: (\d+)',native)
    oom=dict(s.split() for s in Path('/sys/fs/cgroup/memory.events').read_text().splitlines())
    write(p/'failure.json',dict(arm=arm,status='terminated before full protocol completed',error_category=classification,
       retract_decode_error=retract.group() if retract else None,
       real_calibration_requests=count('calibration-0-requests.jsonl'),prewarm_requests=count('warmup.jsonl'),
       finished_heldout_requests=count('heldout-1-requests.jsonl'),matched_native_prefill_allocation_error=where>=0,
       allocated_device_and_host_slots=list(map(int,capacity.groups())) if capacity else None,
       needed_slots=(re.search(r'Try to allocate (\d+) tokens',dump).group(1) if where>=0 else None),
       free_slots=(int(slots.group(2)) if slots else int(retract.group(1)) if retract else None),reported_evictable_slots=(int(slots.group(3)) if slots else None),
       kernel_cgroup_memory_events_after=oom,native_log_sha256=run.sha(p/'server.log'),
       client_traceback=exception))
    failure=run.read(p/'failure.json')
    where_text={'prefill device KV allocation':'prefill 设备 KV 槽分配失败','decode retraction exhausted device KV':'解码撤回请求时设备 KV 槽耗尽','unclassified':'执行中断，详见原始日志'}[classification]
    explanation=''
    if retract:
        explanation=(f'原生 update_running_batch 调用 retract_decode()，撤回至单个请求时可分配设备槽仍为 {retract.group(1)}，在 schedule_batch.py:1472 触发断言并结束服务。最后的日志包括忽略 holding 后已找不到可驱逐叶。预留的 20480 槽是按活跃生成的需求计算，预取与树中已持有的块也占用该池。当前日志未提供每一个节点的具体持有者。')
    (out/'RESULT.md').write_text(f'''# 图 5 回退到原生 8 路入场的本机核验

64 个真实 HTTP 工作流独立推进，GPU 入场及捕获物理 CUDA graph 均为 8，设备池 32768 槽，原生分层主机池 96 GB。每个工作流 10 个阶段，计时请求使用同一文件的 round 1，每次生成 256 token。预热顺序与先前 16 入场组一致，模型与独立训练集沿用冻结 SHA。

**{arm}** 在本次执行中未完成。原生日志归类为{where_text}。已完成 {failure['real_calibration_requests']}/640 个校准请求、{failure['prewarm_requests']}/1280 个预热请求、{failure['finished_heldout_requests']}/640 个留出请求。内核 cgroup 的 oom={oom['oom']}，oom_kill={oom['oom_kill']}。截至失败时未获得完整该臂系统指标。

{explanation}

此配置的完整原图仍不可计时，按预先顺序在其失败后结束。HMM 与 GPU-only 8 入场两臂没有测量，已保留原始部分完成请求。

[原生错误摘录]({arm}/failure-excerpt.log) · [失败与内核记录]({arm}/failure.json) · [原生日志]({arm}/server.log) · [配置与顺序](design.json)
''')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',type=int,default=0)
    parser.add_argument('--out',type=Path,default=HERE/'admission8')
    parser.add_argument('--frozen-source',type=Path,default=HERE/'measured')
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args();source=args.frozen_source.resolve();out=args.out.resolve()
    flows,design=run.input_contract()
    original=run.read(source/'frozen-model.json')
    assert run.sha(source/'model.json')==original['model_sha256']
    assert run.sha(source/'gpu/calibration-0-requests.jsonl')==original['training_sha256']
    design.update(admission_cap=8,physical_cuda_graph_batch=8,worst_case_device_reserve_slots=32768-8*1536,
          device=args.device,arm_order=['kvflow','hmm','gpu'],frozen_model=original['model_sha256'],
          original_data=design['source'],stop_on_original_failure=True,frozen_source=str(source))
    for arm in design['arm_order']:
        t,cmd=run.command(arm,source/'model.json',8)
        for flag in ['--max-running-requests','--cuda-graph-bs','--cuda-graph-max-bs']:
            assert cmd[cmd.index(flag)+1]=='8'
    if not args.run:
        print(json.dumps(design,indent=2))
        return
    out.mkdir(parents=True,exist_ok=False);write(out/'design.json',design)
    write(out/'initial-memory-events.json',dict(epoch=time.time(),cgroup='/sys/fs/cgroup',
        memory_events=dict(s.split() for s in Path('/sys/fs/cgroup/memory.events').read_text().splitlines())))
    shutil.copy2(source/'model.json',out/'model.json')
    shutil.copy2(source/'frozen-model.json',out/'frozen-model.json')
    stop=threading.Event();monitor=threading.Thread(target=resources,args=(args.device,out/'resources.jsonl',stop),daemon=True)
    monitor.start()
    try:
        for arm in design['arm_order']:
            try:
                run.measure(arm,out,args.device,flows,admission=8,frozen_source=source)
            except Exception:
                record_failure(out,arm)
                raise
        report.analyze(out)
    finally:
        stop.set();monitor.join(timeout=15)


if __name__=='__main__':
    main()
