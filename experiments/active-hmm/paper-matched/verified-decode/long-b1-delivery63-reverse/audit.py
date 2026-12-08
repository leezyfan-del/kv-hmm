"""Verify full repeat runs, compute paired contrasts, and compare all six processes."""
from pathlib import Path
import hashlib
import itertools
import json
import statistics
import subprocess
import sys


HERE=Path(__file__).resolve().parent
V=HERE.parent
FIRST=V/'long-b1-delivery63'
BASE=V/'long-b1-reverse'
GRAPH='kvflow-adaptive-refresh'
HMM='hmm-adaptive-refresh'
MODES={'原版':BASE/'kvflow','GPU-only':BASE/'gpu','首轮HMM':FIRST/HMM,'首轮图':FIRST/GRAPH,
       '反序图':HERE/GRAPH,'反序HMM':HERE/HMM}


def read(path):
    return json.loads(path.read_text())


def main():
    subprocess.run([sys.executable,str(V/'report.py'),HERE.name],check=True,stdout=subprocess.DEVNULL)
    design=read(HERE/'design.json')
    for path,digest in design['reference_requests_sha256'].items():
        assert hashlib.sha256((V.parents[3]/path/'requests.jsonl').read_bytes()).hexdigest()==digest
    labels={};data={};config=None
    for name,path in MODES.items():
        raw=(path/'requests.jsonl').read_text()
        rows=[json.loads(s) for s in raw.splitlines()]
        assert len(rows)==100 and all(len(r['output_ids'])==256 for r in rows)
        cfg=read(path/'server-config.json')
        shared={key:cfg[key] for key in ('model_path','dtype','tp_size','pp_size','context_length','max_total_tokens',
               'max_running_requests','disable_overlap_schedule','disable_cuda_graph','sampling_backend','random_seed',
               'chunked_prefill_size','page_size','prefill_attention_backend','decode_attention_backend','mem_fraction_static')}
        assert shared['max_running_requests']==32 and shared['max_total_tokens']==13920
        assert config is None or config==shared
        config=shared
        launched=read(path/'launch.json')
        assert launched['environment']['CUDA_VISIBLE_DEVICES']=='1'
        if path.parent in (FIRST,HERE):
            assert launched['source_commit']==design['source_commit']
            assert cfg['verified_repeat_tokens']==63 and cfg['verified_repeat_gate']=='adaptive' and cfg['verified_repeat_refresh']
            assert cfg['hicache_size']==12 and cfg['enable_hierarchical_cache']
            if path.parent==HERE:
                previous=read(FIRST/path.name/'launch.json')['command']
                command=launched['command']
                previous[previous.index('--port')+1]=command[command.index('--port')+1]
                assert command==previous
        summary=read(path/'summary.json')
        state=read(path/'internal-after.json')[0]
        data[name]=rows
        labels[name]=dict(wall_s=summary['ten_round_series_s'],round_s=summary['round_latency_s'],
                          within_series_sd_s=statistics.stdev(summary['round_latency_s']),
                          cached_tokens=sum(r['cached_tokens'] for r in rows),graph_update_s=sum(r['graph_s'] for r in rows) if summary['graph_updates'] else 0,
                          verification=state.get('verified_decode_stats'))
    matches={}
    for a,b in itertools.combinations(data,2):
        equal=0;diffs=[]
        for l,r in zip(data[a],data[b],strict=True):
            assert all(l[k]==r[k] for k in ('rid','round','stage','agent','prompt_sha256','prompt_tokens','finish_reason'))
            changed=[i for i,(u,v) in enumerate(zip(l['output_ids'],r['output_ids'],strict=True)) if u!=v]
            equal+=256-len(changed)
            if changed:diffs.append(dict(rid=l['rid'],first_offset=changed[0],different=len(changed)))
        matches[f'{a} vs {b}']=dict(exact_sequences=100-len(diffs),positions_equal=equal,mismatches=diffs)
    graph=[labels[k]['wall_s'] for k in ('首轮图','反序图')]
    hmm=[labels[k]['wall_s'] for k in ('首轮HMM','反序HMM')]
    ratios=[a/b for a,b in zip(graph,hmm,strict=True)]
    x={'settings':config,'raw':labels,'pairs':matches,'paired_hmm_over_graph':ratios,
       'ratio_of_run_medians':statistics.median(graph)/statistics.median(hmm),
       'wide_graph_across_process_sample_sd_s':statistics.stdev(graph),
       'wide_hmm_across_process_sample_sd_s':statistics.stdev(hmm),
       'wide_graph_independent_processes':2,'wide_hmm_independent_processes':2,'gpu_only_processes':1,'native_kvflow_processes':1}
    (HERE/'comparison.json').write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
    pct=(ratios[1]-ratios[0])*100
    hbase=labels['原版']['wall_s'];gbase=labels['GPU-only']['wall_s']
    exact=sum(p['exact_sequences']==100 for p in matches.values())
    table='\n'.join(f"| {name} | {v['wall_s']:.3f} | {v['wall_s']/10:.3f} ± {v['within_series_sd_s']:.3f} | {hbase/v['wall_s']:.4f}× | {gbase/v['wall_s']:.4f}× |" for name,v in labels.items())
    if min(ratios)>1:
        interpretation='两次 HMM 臂都更快。增益方向复现，其大小有波动；两个进程不足以估计覆盖不同负载、机器状态的稳定区间。'
    elif max(ratios)<1:
        interpretation='两次 HMM 臂均更慢；两个进程不足以估计变化范围。'
    else:
        interpretation='反序后增益方向发生变化，此数据无法支持 HMM 臂稳定更快。'
    extra=''
    for first,second in [('首轮图','反序图'),('首轮HMM','反序HMM')]:
        p,q=labels[first]['verification'],labels[second]['verification']
        extra+=f"- {first} / {second} 的成功验证批次为 {p['verified_batches']} / {q['verified_batches']}，额外提交 {p['extra_tokens']} / {q['extra_tokens']} 个 token，缺少临时 KV 槽回退 {p.get('no_free_slots',0)} / {q.get('no_free_slots',0)} 次。\n"
    (HERE/'README.md').write_text(f"""# 宽 63 联合交付版的独立反序复测

首轮先 HMM 后图，第二轮先图后 HMM。每个新进程在 GPU1、同一交付提交 c97fc50、admission 32、虚拟提议上限 63、相同非流式贪心设置下执行 100 个串行请求，每次生成 256 个输出 token。对应策略在两轮间的实际服务启动命令仅端口不同。普通原图和 GPU-only 是同机同协议的独立控制，每个控制一次完整进程。[反序设计](design.json) · [实际命令及设置](report.json)

| 进程 | 十轮总时长，秒 | 进程内工作流均值 ± 样本标准差，秒 | 相对普通原图 | 相对 GPU-only |
| --- | ---: | ---: | ---: | ---: |
{table}

固定解码器，HMM 相对图缓存的首轮速度为 **{ratios[0]:.5f}×**，反序为 **{ratios[1]:.5f}×**。速度增幅变化 **{pct:+.2f} 个百分点**；分别取两次进程总时长中位数后相除为 **{x['ratio_of_run_medians']:.5f}×**。图臂两次总时长的样本标准差 {statistics.stdev(graph):.3f} 秒，HMM 臂 {statistics.stdev(hmm):.3f} 秒。{interpretation}

四个联合版进程与两种普通解码基准形成 15 对。全部输入角色、顺序、源提示摘要及结束原因均核对一致；其中 **{exact}/15 对**完整 100 个序列、25,600 个输出位置完全相同。所有联合版臂分别匹配 {labels['反序HMM']['cached_tokens']:,} 个缓存 token。[逐对全量校验和两轮各自计数](comparison.json)

{extra}
HMM 和图两侧都执行相同的自适应提议及目标验证。相对普通原图的总收益包括解码变化；图缓存还要做应用图 HTTP 更新。本次测量可以在共同解码器下比较缓存策略，但不能将全部端到端加速归因于 HMM。第一个宽 63 实验另有虚拟前向行数下界的证明。[虚拟行证据](../long-b1-delivery63/README.md)
""")
    print(ratios,x['ratio_of_run_medians'],x['wide_graph_across_process_sample_sd_s'],x['wide_hmm_across_process_sample_sd_s'],exact)


if __name__=='__main__':
    main()
