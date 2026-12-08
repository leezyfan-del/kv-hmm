"""128 frozen four-turn PEER workflows on four fresh, non-overlapped, single-GPU services."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
FIG=HERE.parent
sys.path.insert(0,str(FIG))
import run as base
from workload import assets,tokenizer,read_frozen,run_lanes,dump,digest,client,ROLES,ROOT
sys.path.insert(0,str(FIG/'parity'))
from audit import compare,load

SOURCE=ROOT/'runtime/kvflow-hmm-delivery'
REV='c97fc50b9fa01a24f488b80db6ca5bd957a4d84c'
TRAINED=FIG/'runs/agent-hmm.json'
CAPTURE=FIG/'runs/captured-inputs.jsonl'
ARMS={'gpu':'gpu','kvflow':'kvflow','graph-delivery63':'kvflow','hmm-delivery63':'hmm'}


def read(p):
    return json.loads(p.read_text())


def checked_inputs():
    cohort,train,templates,sources=assets()
    tok=tokenizer();groups,trace=read_frozen(CAPTURE,cohort,templates,tok)
    manifest=read(FIG/'runs/capture-manifest.json')
    assert trace==manifest['immutable_trace_sha256'] and digest(TRAINED.read_bytes())==manifest['role_model_sha256']
    assert sources==manifest['source_hashes'] and digest((base.MODEL/'tokenizer.json').read_bytes())==manifest['tokenizer_sha256']
    independent_log=FIG/'runs/capture/independent-calibration/requests.jsonl'
    training=read(TRAINED)['metadata']
    assert training['training_log']==digest(independent_log.read_bytes()) and training['observations']==32
    assert set(training['training_workflow_ids']).isdisjoint(groups)
    assert list(groups)==[r['workflow_id'] for r in cohort] and len(groups)==128 and len(train)==8
    return cohort,templates,tok,groups,manifest


def run_arm(device,out,name,assets_):
    cohort,temps,tok,groups,manifest=assets_
    arm=ARMS[name];f=out/name;f.mkdir()
    flags=['--disable-overlap-schedule']
    tree=base.BASE;rev=base.REVS[tree]
    if 'delivery' in name:
        tree=SOURCE;rev=REV
        flags+=['--verified-repeat-tokens','63','--verified-repeat-gate','adaptive','--verified-repeat-refresh']
    with base.service(device,arm,f,TRAINED,source=tree,source_revision=rev,extra_flags=flags) as url:
        config=read(f/'server-config.json');assert config['disable_overlap_schedule'] and config['page_size']==1
        assert config['max_total_num_tokens']==32768 and config['max_running_requests']==128
        assert config['tp_size']==config['pp_size']==1 and bool(config.get('hmm_cache_model'))==(arm=='hmm')
        if 'delivery' in name:
            assert config['verified_repeat_tokens']==63 and config['verified_repeat_refresh'] and config['verified_repeat_gate']=='adaptive'
        with client() as http:
            r=http.get(url+'/get_server_info',timeout=20);r.raise_for_status()
            before=r.json()['internal_states'][0]
        dump(f/'internal-before.json',before)
        log=f/'server.log';pos=log.stat().st_size
        obs,summ=run_lanes(url,cohort,temps,tok,arm,groups)
        with log.open('rb') as infile:
            startup=infile.read(pos).decode(errors='replace');measured=infile.read().decode(errors='replace')
        alloc='\n'.join(s for s in startup.splitlines() if 'KV Cache is allocated' in s or 'host size:' in s)
        summ.update(frozen_trace_sha256=manifest['immutable_trace_sha256'],role_model_sha256=manifest['role_model_sha256'])
        base.write_run(f,obs,summ,alloc+'\n'+measured)
        assert len(obs)==512 and all(r['input_ids']==groups[r['workflow_id']][r['stage']]['input_ids'] for r in obs)
        assert summ['concurrent_inflight_http_peak']==128
    print(name,summ['group_makespan_s'],summ['max_observed_decode_batch'],flush=True)


def report(out):
    arms={};requests={}
    for name,policy in ARMS.items():
        f=out/name;s=read(f/'summary.json');bef=read(f/'internal-before.json');aft=read(f/'internal-after.json')[0]
        records=requests[name]=load(f)
        role_counts=Counter(r['agent'] for r in records.values())
        assert role_counts=={role:128 for role in ROLES} and s['concurrent_inflight_http_peak']==128
        def delta(key):
            a=aft.get(key,{});b=bef.get(key,{})
            return {k:a.get(k,0)-b.get(k,0) for k in set(a)|set(b) if isinstance(a.get(k,0),int) and isinstance(b.get(k,0),int)}
        hmm=delta('hmm_cache_stats');verify=delta('verified_decode_stats')
        if policy=='hmm':assert hmm.get('observations')==512
        arms[name]=dict(group_s=s['group_makespan_s'],mean_workflow_s=s['mean_workflow_s'],native_decode_peak=s['max_observed_decode_batch'],
            native_prefill_peak=s['max_observed_prefill_batch'],http_peak=s['concurrent_inflight_http_peak'],output_tokens=s['output_tokens'],
            output_tokens_s=s['output_tokens']/s['group_makespan_s'],graph_updates=s['graph_updates'],graph_http_s=s['graph_http_s'],
            cache_tokens=s['cached_tokens'],stop_type_counts=dict(Counter(r['finish_reason']['type'] for r in records.values())),
            roles=dict(role_counts),measured_verified_counter_delta=verify,measured_hmm_counter_delta=hmm)
    pairs={f'{a}/{b}':compare(requests[a],requests[b]) for a,b in combinations(ARMS,2)}
    for p in pairs.values():
        assert sum(st['same_input'] for st in p['roles'].values())==512
    for n,r in arms.items():
        r['observed_group_time_over_gpu']=r['group_s']/arms['gpu']['group_s']
        r['observed_speed_over_gpu_only']=arms['gpu']['group_s']/r['group_s']
    dump(out/'comparison.json',dict(arms=arms,pairs=pairs))
    tab=['| 配置 | 整组秒数 | 论文归一化速度（GPU-only 为 1） | 单工作流均值（秒） | 输出 token/s | HTTP 峰值 | 实际 GPU decode 峰值 | 验证批 | HMM 观测 |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for n,r in arms.items():
        tab.append(f"| {n} | {r['group_s']:.3f} | {r['observed_speed_over_gpu_only']:.4f}× | {r['mean_workflow_s']:.3f} | {r['output_tokens_s']:.1f} | {r['http_peak']} | {r['native_decode_peak']} | {r['measured_verified_counter_delta'].get('verified_batches',0)} | {r['measured_hmm_counter_delta'].get('observations',0)} |")
    tab+=['','| 逐请求配对 | 完整输入相同 | 输出和停止原因完全相同 |','|---|---:|---:|']
    for k,p in pairs.items():tab.append(f"| {k} | 512/512 | {p['full_outputs_and_stops']}/512 |")
    k='kvflow/hmm-delivery63';v=pairs[k]['full_outputs_and_stops']
    text=f"交付 HMM 和普通有图 KVFlow 有 {v}/512 个请求的输出、停止原因完全一致。"
    if v==512:text+=f"其等输出整组速度比为 {arms['kvflow']['group_s']/arms['hmm-delivery63']['group_s']:.4f}×。"
    else:text+="这组计时不能认定为同输出任务的加速。"
    (out/'RESULT.md').write_text('\n'.join(['# 图 7 本机 128 工作流的交付版对照','',
        '四个全新服务进程使用同一 RTX 4090、BF16 Llama-3.1-8B、32,768 个设备 KV token 槽、最多 128 请求入场。全部关闭 overlap，分层缓存臂各用 6 GB 主机池。输入来自之前实测捕获的 128 个四步独立工作流，以共同屏障开始，每个实例等待自己的前一步 HTTP 返回。每步使用先前归档的完整输入，实际返回由本臂重新生成。每臂仅一组。','',*tab,'',text,'',
        '计数取实测请求前后服务状态差值。冻结交付版仅在真实 decode 批量为 1 时尝试请求内验证；多请求批量使用普通目标模型解码。每角色 128 次请求。','',
        '[逐角色、逐请求、首分歧和全部服务计数](comparison.json) · [数据来源和再现](../README.md)'])+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--device',type=int,default=0)
    parser.add_argument('--out',type=Path,default=HERE/'runs')
    args=parser.parse_args();inputs=checked_inputs()
    if not args.run:
        print(json.dumps(dict(instances=len(inputs[3]),requests=sum(map(len,inputs[3].values())),
             frozen_sha=inputs[4]['immutable_trace_sha256'],model_sha=inputs[4]['role_model_sha256'],
             override_all=['--disable-overlap-schedule'],role_counts={r:128 for r in ROLES})))
        return
    out=args.out.resolve();out.mkdir(exist_ok=False,parents=True)
    for name in ARMS:run_arm(args.device,out,name,inputs)
    report(out)


if __name__=='__main__':main()
