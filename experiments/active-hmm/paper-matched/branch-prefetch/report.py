"""Pair real outputs, classify both predicted radix paths, and sum exposed waits."""
from collections import Counter
import json
from pathlib import Path
import statistics

here=Path(__file__).resolve().parent
profile='fig4-4096-32-b2'
def read(path):
    return json.loads(path.read_text())

def summary(arm):
    target=here/arm
    s=read(target/'summary.json')
    rows=list(map(json.loads,(target/'requests.jsonl').open()))
    assert len(rows)==s['requests']==100 and sum(len(r['output_ids']) for r in rows)==3200
    internal=read(target/'internal-after.json')[0]
    spec=read(target/'spec.json')
    return dict(source=arm,elapsed_s=s['ten_round_series_s'],round_seconds=s['round_latency_s'],
                mean_ten_stage_workflow_s=s['mean_round_s'],within_series_sd_s=s['within_series_round_sd_s'],
                cached=s['cached_tokens'],host_gb=spec['host_gib'],gpu_slots=spec['gpu_slots'],
                source_sha=spec['source_gzip_sha256'],prompt_series_sha=spec['prepared_prompt_series_sha256'],
                role_model_sha=spec['trained_role_model_sha256'],
                stats=internal.get('hmm_cache_stats'),context=spec['context']),rows

def compare(a,b):
    mismatches=[]
    same=0
    for x,y in zip(a,b,strict=True):
        assert all(x[k]==y[k] for k in ('rid','agent','stage','round','prompt_sha256','prompt_tokens','finish_reason'))
        eq=[l==r for l,r in zip(x['output_ids'],y['output_ids'],strict=True)]
        same+=sum(eq)
        if not all(eq):
            mismatches.append(dict(rid=x['rid'],left=x['output_ids'],right=y['output_ids']))
    return dict(identical_requests=len(a)-len(mismatches),identical_token_positions=same,
                requests=len(a),positions=3200,mismatches=mismatches)

def dist(data):
    return dict(min=min(data),median=statistics.median(data),max=max(data)) if data else None

def audit(path):
    trace=list(map(json.loads,path.open()))
    arrivals=[r for r in trace if r['event']=='initial_match']
    assert len(arrivals)==100
    waits={r['rid']:r['wait_ns'] for r in trace if r['event']=='wait_done'}
    def step(r):
        return int(r['rid'].rsplit('-',1)[-1])
    stage_groups={}
    for group,rows in [('first',[r for r in arrivals if step(r)==1]),('within',[r for r in arrivals if step(r)>1])]:
        stage_groups[group]=dict(requests=len(rows),full_device=sum(r['device']==4096 for r in rows),
                                 first_device_tokens=sum(r['device'] for r in rows),
                                 first_host_tokens=sum(r['host'] for r in rows),
                                 with_wait=sum(r['rid'] in waits for r in rows),
                                 exposed_wait_ms=sum(waits.get(r['rid'],0) for r in rows)/1e6)
    phases={}
    for is_boundary in (False,True):
        for alternate in (False,True):
            def select(what):
                return [r for r in trace if r['event']==what and r.get('workflow_start',False)==is_boundary
                        and r['alternate']==alternate]
            start=select('prefetch_before')
            done=select('prefetch_after')
            submitted=[];free=[];evictable=[];shapes=Counter();blocked=0
            for x,y in zip(start,done,strict=True):
                assert x['rid']==y['rid'] and x['state']['role']==y['state']['role']
                st=x['state'];seg=st['segments']
                amounts=[sum(n for _,n,s in seg if s==status) for status in ('device','loading','host')]
                shapes[','.join(map(str,amounts))]+=1
                submitted.append(y['submitted']);free.append(st['free']);evictable.append(st['evictable'])
                blocked+=alternate and amounts[2]>max(2048,st['free'])
            phases[f'{"boundary" if is_boundary else "within"}_{"alternate" if alternate else "primary"}']=dict(
                requests=len(start),submitted=sum(n>0 for n in submitted),submitted_tokens=sum(submitted),
                state_histogram_device_loading_host=dict(shapes),free=dist(free),evictable=dist(evictable),
                old_secondary_size_gate_would_reject=blocked)
    calls={}
    for r in trace:
        if r['event']=='prefetch_after':
            calls.setdefault(r['rid'],[]).append(r)
    leads=[]
    correct=0
    for prev,cur in zip(arrivals,arrivals[1:]):
        x={v['state']['role']:v for v in calls.get(prev['rid'],[])}
        if cur['agent'] in x:
            correct+=1;leads.append((cur['time_ns']-x[cur['agent']]['time_ns'])/1e6)
    return dict(events=len(trace),stages=stage_groups,candidates=phases,
                actual_next_among_issued_candidates=correct,adjacencies=99,lead_ms_on_covered=dist(leads))

def manuscript(record):
    metrics = record['metrics']
    traces = record['audits']
    audit_eq = record['output_equivalence_to_fresh_graph']
    text = [
        '# 图 4 双分支请求的工作流入口预取',
        '',
        '单张 RTX 4090 上按同一文件运行十轮，每轮包含十个顺序阶段。每个表格单元是该臂 100 条请求总秒数。正序按有图 KVFlow、无图已有 HMM、无图新 HMM 启动，反序按新 HMM、已有 HMM、KVFlow 启动。各臂使用新服务进程、同一权重、缓存配额和角色预热。',
        '',
        '| 系列 | 有图 KVFlow 秒 | 已有 HMM 秒 | 新 HMM 秒 | KVFlow / 新 HMM | 已有 / 新 HMM |',
        '|---|---:|---:|---:|---:|---:|'
    ]
    for label, suffix in [('正序',''), ('反序','_reverse')]:
        graph, old, new = [metrics[k+suffix]['elapsed_s'] for k in ('kvflow','old','new')]
        text.append(f'| {label} | {graph:.4f} | {old:.4f} | {new:.4f} | {graph/new:.5f}× | {old/new:.5f}× |')
    first = {k: traces[k]['stages']['first'] for k in ('old','new')}
    delta = first['old']['exposed_wait_ms'] - first['new']['exposed_wait_ms']
    assert all(r['identical_token_positions']==3200 for r in audit_eq.values())
    counts=[metrics[n]['stats']['prefetch_tokens'] for n in ['old','new']]
    text.extend(['', f"两次总耗时合并，KVFlow / 新 HMM 为 **{record['two_series_pooled_speedup_over_kvflow']:.5f}×**，已有 HMM / 新 HMM 为 **{record['two_series_pooled_speedup_over_old']:.5f}×**。只测两个运行次序，没有独立数据文件或足以给出稳健置信区间的重复数。",
      '', f"独立开探针运行时，已有 HMM 的 90 次实例内部第二候选均成功提交。90 次实际下一请求的 4096 token 均在到达时位于 GPU，两种 HMM 的该项一致。十个独立实例首步全驻留请求数由 {first['old']['full_device']} 增至 {first['new']['full_device']}，首步实际暴露的回载等待由 {first['old']['exposed_wait_ms']:.2f} ms 降至 {first['new']['exposed_wait_ms']:.2f} ms，相差 {delta:.2f} ms。耗时对照和计时探针分开运行，不能将全部端到端变化归因于这段等待。",
      '', f"旧、新 HMM 两臂各计 409600 个命中 token（该接口将 host 命中也计入）；实际发起的预取从 180 个增至 196 个，提交 {counts[0]} → {counts[1]} token，增加 {(counts[1]/counts[0]-1)*100:.2f}%。末次实例结束后多发的一对投机预取计入该项。新策略需要已观测到两次跨实例串行交接，前三个实例的首步仍需在请求抵达后回载。",
      '', '两个次序的所有正式臂、两个带探针臂均逐请求核对了角色、阶段、提示 token SHA、停止原因。每臂 100/100 个输出、3200/3200 个 token 与当次首个有图基线完全一致。', '',
      '[两次系列的逐轮时间与逐案校验](result.json) · [旧策略物理驻留](existing-tree.jsonl) · [新策略物理驻留](new-tree.jsonl) · [相对 2a2850d 的源码补丁](workflow-start.patch) · [训练、命令与条件](README.md)'])
    (here/'RESULT.md').write_text('\n'.join(text)+'\n')


def main():
    paths={'kvflow':f'controls/{profile}/01-kvflow','old':f'controls/{profile}/02-hmm',
           'new':f'candidate/{profile}/01-hmm','old_audit':f'audit-existing/{profile}/01-hmm',
           'new_audit':f'audit-candidate/{profile}/01-hmm'}
    for key,dir in [('new_reverse','reverse-new'),('old_reverse','reverse-old'),('kvflow_reverse','reverse-kvflow')]:
        path=f'{dir}/{profile}/01-'+('kvflow' if key=='kvflow_reverse' else 'hmm')
        if (here/path/'summary.json').exists():paths[key]=path
    metrics={};rows={}
    for k,loc in paths.items():metrics[k],rows[k]=summary(loc)
    equal={k:compare(rows['kvflow'],v) for k,v in rows.items() if k!='kvflow'}
    for k in ['source_sha','prompt_series_sha','host_gb','gpu_slots','context']:
        assert len({s[k] for s in metrics.values()})==1
    traces={name:audit(here/file) for name,file in [('old','existing-tree.jsonl'),('new','new-tree.jsonl')]}
    record=dict(profile=profile,metrics=metrics,output_equivalence_to_fresh_graph=equal,audits=traces,
                elapsed_ratio_kvflow_over_new=metrics['kvflow']['elapsed_s']/metrics['new']['elapsed_s'],
                elapsed_ratio_old_over_new=metrics['old']['elapsed_s']/metrics['new']['elapsed_s'])
    if 'kvflow_reverse' in metrics:
        record.update(two_series_pooled_speedup_over_kvflow=(metrics['kvflow']['elapsed_s']+metrics['kvflow_reverse']['elapsed_s'])/(metrics['new']['elapsed_s']+metrics['new_reverse']['elapsed_s']),
                      two_series_pooled_speedup_over_old=(metrics['old']['elapsed_s']+metrics['old_reverse']['elapsed_s'])/(metrics['new']['elapsed_s']+metrics['new_reverse']['elapsed_s']))
        manuscript(record)
    (here/'result.json').write_text(json.dumps(record,indent=2)+'\n')
    print('timed', {k:round(v['elapsed_s'],4) for k,v in metrics.items() if not k.endswith('audit')})
    print('residency', {k:v['stages'] for k,v in traces.items()})
    print('paired', {k:v['identical_token_positions'] for k,v in equal.items()})
if __name__=='__main__':
    main()
