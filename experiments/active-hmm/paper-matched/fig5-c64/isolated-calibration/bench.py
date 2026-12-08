"""Figure 5, 64 real asynchronous workflows, with calibration kept out of all three fresh cache pools."""
import argparse
from collections import Counter
from pathlib import Path
import re
import shutil
import sys
import threading
import time
import traceback

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import run
from recovery8 import resources
import report

ORDER=['kvflow','hmm','gpu']
HOST=132
FROZEN=HERE.parent/'measured'
CANDIDATE=(run.ROOT/'runtime/kvflow-hmm-delivery','c97fc50b9fa01a24f488b80db6ca5bd957a4d84c')


def read_events():
    return {k:int(v) for k,v in (s.split() for s in Path('/sys/fs/cgroup/memory.events').read_text().splitlines())}


def design():
    flows,c=run.input_contract();l=run.read(FROZEN/'frozen-model.json')
    assert run.sha(FROZEN/'model.json')==l['model_sha256'] and run.sha(FROZEN/'gpu/calibration-0-requests.jsonl')==l['training_sha256']
    cap=run.read(HERE.parent/'host-capacity.json')
    assert cap['clean_protocol']['gpu']['full']['unique_kv_tokens']==982391
    c.update(host_decimal_gb=HOST,admission_cap=16,physical_cuda_graph_batch=16,
        calibration_in_measured_process=False,formal_services_received_round0=False,arm_order=ORDER,
        external_calibration_requests=640,frozen_model_sha256=l['model_sha256'],training_trace_sha256=l['training_sha256'],
        host_slots_estimate=HOST*10**9//131072,fixed_and_heldout_max_radix_slots=982391,
        graph_and_gpu_revision='1224da8efbd4c75ee84d20815ac171ccb25939d8',hmm_revision=CANDIDATE[1],
        older_96gb_hmm_revision='22ab2619dff97589c10282a71de6da623f4a8785',verification_enabled=False,
        role_cache='prefix lookahead on, host lookahead off (same flags as original 96 GB HMM)',clean_132gb_spare_slots=cap['clean_132gb_spare_slots'],pinned_tensor_gib=128,
        warmup_calls_per_arm=1280,measured_calls_per_arm=640,expected_output_token_count=163840)
    for a in ORDER:
        tree,cmd=run.command(a,FROZEN/'model.json',16,HOST,CANDIDATE if a=='hmm' else None)
        assert cmd[cmd.index('--max-total-tokens')+1]=='32768' and cmd[cmd.index('--max-running-requests')+1]=='16'
        if a!='gpu':assert cmd[cmd.index('--hicache-size')+1]=='132'
    return flows,c


def failed(arm,folder,prior):
    native=(folder/'server.log').read_text(errors='replace')
    match=re.search(r'(?:Prefill|Decode) out of memory\.|AssertionError: No space left for only one request',native)
    start=max(0,match.start()-3500) if match else max(0,len(native)-24000)
    (folder/'failure-excerpt.log').write_text(native[start:start+24000])
    after=read_events()
    n=lambda name:len(run.records(folder/name)) if (folder/name).exists() else 0
    run.fig.write_json(folder/'failure.json',dict(arm=arm,driver_exception=traceback.format_exc(),
        native_marker=match.group() if match else None,log_sha256=run.sha(folder/'server.log'),
        finished_heldout_requests=n('heldout-1-requests.jsonl'),warmup_replies=n('warmup.jsonl'),
        cgroup_events_prior=prior,cgroup_events_after=after,cgroup_events_delta={k:v-prior[k] for k,v in after.items()}))


def summarize(out):
    data=report.paired_if_complete(out)
    armdata={}; order=run.read(out/'design.json')['arm_order']
    expected_warm=run.read(out/'frozen-model.json')['warmup_role_order']
    for name,s in data['modes'].items():
        d=out/name
        assert not (d/'calibration.json').exists() and not (d/'calibration-0-requests.jsonl').exists()
        w=run.records(d/'warmup.jsonl');measured=run.records(d/'heldout-1-requests.jsonl')
        assert [x['rid'] for x in w]==[f'warm-{k}-{role}' for role in expected_warm for k in range(2)]
        assert len(measured)==640 and all(r['input_tokens']==1280 and len(r['output_ids'])==256 for r in measured)
        state=run.read(d/'server-final.json')['internal_states'][0].get('hmm_cache_stats',{})
        if name=='hmm':assert state.get('observations')==640
        assert s['peak_client_inflight']==64
        armdata[name]=dict(group_s=s['inclusive_group_s'],last_reply_s=s['last_completion_s'],mean_s=s['mean_workflow_s'],p95_s=s['workflow_p95_s'],
            relative_gpu=data['normalized_gpu_only_makespan'].get(name),warmup_s=s['warmup_s'],http=s['peak_client_inflight'],
            real_gpu=s['scheduler_peak_sampled_real_decode'],max_queue=s['scheduler_peak_queue'],tokens_s=163840/s['inclusive_group_s'],
            cache_http_sum=s['cached_tokens'],cached_lengths=dict(Counter(r['cached_tokens'] for r in measured)),graph_updates=s['graph_updates'],graph_http_s=s['graph_http_s'],
            host_pool_log=s['actual_pool_slots'],hmm=state)
    run.fig.write_json(out/'audit.json',dict(arms=armdata,failed=data['failed'],paired=data['paired']))
    lines=['# 图 5，64 路独立工作流与外置校准','',
        '每个正式臂从独立冷服务开始，按固定次序只做 1280 次固定前缀预热，再计 64×10 个真实请求、163840 个输出 token。训练在先前独立校准进程完成，原图、HMM 及 GPU-only 都在新协议下重新计时。','',
        '| 配置 | 整组秒数 | 最后回复秒数 | 单实例均值 / P95 秒 | 输出 token/s | HTTP 峰 | 真实 GPU decode 峰 | 缓存计数 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for n in order:
        if n not in armdata:
            lines.append(f"| {n} | 未完成 {data['failed'][n]['finished_heldout_requests']}/640 | — | — | — | — | — | — |")
            continue
        x=armdata[n]
        lines.append(f"| {n} | {x['group_s']:.3f} | {x['last_reply_s']:.3f} | {x['mean_s']:.3f} / {x['p95_s']:.3f} | {x['tokens_s']:.1f} | {x['http']} | {x['real_gpu']} | {x['cache_http_sum']} |")
    for k,p in data['paired'].items():
        note=f"{p['elapsed_ratio']:.4f}×" if p['exact_requests']==640 else '存在输出差异，耗时比不能解释为等输出加速'
        lines+=['',f"{k} 逐请求输入和停止全等，{p['exact_requests']}/640 个请求的全部输出相同，{p['identical_token_positions']}/163840 个 token 位置相同。{note}。"]
    lines+=['','[逐实例时延、全部首差异及完整原始统计](comparison.json) · [预算、源文件和模型 SHA](design.json) · [实际 HMM 与 GPU 计数](audit.json)']
    (out/'RESULT.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true')
    p.add_argument('--out',type=Path,default=HERE/'runs');p.add_argument('--device',type=int,default=0)
    a=p.parse_args();flows,record=design();record['physical_device']=a.device
    if not a.run:
        print(run.json.dumps(record,indent=2));return
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    run.fig.write_json(out/'design.json',record)
    for n in ('model.json','frozen-model.json'):shutil.copy2(FROZEN/n,out/n)
    stop=threading.Event()
    monitor=threading.Thread(target=resources,args=(a.device,out/'resources.jsonl',stop),daemon=True);monitor.start()
    try:
        for arm in ORDER:
            prior=read_events()
            run.fig.write_json(out/f'{arm}-before.json',dict(epoch=time.time(),memory_events=prior,
                   memory_current=int(Path('/sys/fs/cgroup/memory.current').read_text())))
            try:
                run.measure(arm,out,a.device,flows,admission=16,frozen_source=FROZEN,host_gb=HOST,replay_calibration=False,source=CANDIDATE if arm=='hmm' else None)
            except Exception:
                failed(arm,out/arm,prior)
            run.fig.write_json(out/f'{arm}-after.json',dict(epoch=time.time(),memory_events=read_events(),
                   memory_current=int(Path('/sys/fs/cgroup/memory.current').read_text())))
        summarize(out)
    finally:
        stop.set();monitor.join(timeout=15)


if __name__=='__main__':main()
