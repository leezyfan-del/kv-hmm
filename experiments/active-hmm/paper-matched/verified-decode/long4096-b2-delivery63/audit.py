"""Independently reconstruct every prompt, check six cross-arm pairs, and report raw Figure 4 timings."""
import collections
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys

import run


HERE=run.HERE
LABELS={'kvflow':'原图普通 KVFlow','hmm-adaptive-refresh':'HMM 缓存 + 自适应验证','kvflow-adaptive-refresh':'原图缓存 + 自适应验证','gpu':'GPU-only'}
H='hmm-adaptive-refresh';G='kvflow-adaptive-refresh'


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def prompts():
    d=read(HERE/'design.json');p=d['profile']
    compressed=(run.ROOT/'datasets/synthetic'/p['file']).read_bytes()
    assert hashlib.sha256(compressed).hexdigest()==p['sha256']
    src=json.loads(gzip.decompress(compressed))
    expected=[]
    assert len(src['agents'])==20 and len(src['stages'])==len(src['runs'])==10
    for rid,steps in enumerate(src['runs'],1):
        for stage,item in enumerate(steps,1):
            assert len(src['stages'][stage-1])==2 and item['agent'] in src['stages'][stage-1]
            seq=src['agents'][item['agent']]+item['suffix']
            assert len(seq)==4352
            digest=hashlib.sha256(struct.pack('<'+'I'*len(seq),*seq)).hexdigest()
            expected.append((f"{p['profile']}-invocation-{rid}-stage-{stage}",rid,stage,item['agent'],digest,4352))
    return expected


def compare(x,y):
    matched=0;diffs=[]
    for a,b in zip(x,y,strict=True):
        assert a['rid']==b['rid'] and a['finish_reason']==b['finish_reason']
        mismatch=[i for i,(u,v) in enumerate(zip(a['output_ids'],b['output_ids'],strict=True)) if u!=v]
        matched+=256-len(mismatch)
        if mismatch:diffs.append(dict(rid=a['rid'],first_mismatch_zero_based=mismatch[0],different_positions=len(mismatch)))
    return dict(exact=len(x)-len(diffs),positions=matched,mismatches=diffs)


def audit():
    status=read(HERE/'status.json')
    assert set(status)==set(run.ORDER)
    subprocess.run([sys.executable,str(run.VERIFIED/'report.py'),HERE.name],check=True,stdout=subprocess.DEVNULL)
    e=prompts();table={};timing={};failures={}
    cfg_common=None
    hardware=lines(HERE/'gpu1-hardware.jsonl')
    for arm in run.ORDER:
        path=HERE/arm;log=(path/'server.log').read_text(errors='replace')
        rows=lines(path/'requests.jsonl') if (path/'requests.jsonl').exists() else []
        keys=('rid','round','stage','agent','prompt_sha256','prompt_tokens')
        assert [tuple(r[k] for k in keys) for r in rows]==e[:len(rows)]
        assert all(r['finish_reason']=={'type':'length','length':256} and len(r['output_ids'])==256 for r in rows)
        if status[arm]:
            failures[arm]=dict(exit_code=status[arm],persisted_rows=len(rows),exceptions=[
                s for s in log.splitlines() if re.search(r'Traceback|RuntimeError|Error:|[Oo]ut of memory|AssertionError',s)][-8:])
            continue
        assert len(rows)==100 and not re.search(r'Traceback \(most recent call last\)|Error during load operation',log),path
        cfg=read(path/'server-config.json');launch=read(path/'launch.json');spec=read(path/'spec.json')
        assert launch['environment']['CUDA_VISIBLE_DEVICES']=='1' and spec['device']==1 and spec['gpu_slots']==13920
        assert launch['source_commit']==(run.REV if arm in (H,G) else run.OLD)
        keys=('dtype','model_path','max_total_tokens','context_length','tp_size','pp_size','max_running_requests',
              'page_size','chunked_prefill_size','prefill_attention_backend','decode_attention_backend','disable_cuda_graph',
              'disable_overlap_schedule','sampling_backend','random_seed','mem_fraction_static')
        cfg_sub={k:cfg[k] for k in keys};assert cfg_common is None or cfg_sub==cfg_common;cfg_common=cfg_sub
        assert cfg['max_running_requests']==32 and cfg['context_length']==4640 and cfg['max_total_tokens']==13920
        assert bool(cfg['enable_hierarchical_cache'])==(arm!='gpu')
        assert cfg['disable_cuda_graph'] and cfg['disable_overlap_schedule']
        slots=None
        if arm!='gpu':
            match=re.search(r'device size: (\d+), host size: (\d+)',log)
            assert match
            slots=list(map(int,match.groups()))
            assert slots==[13920,15_000_000_000//131072] and spec['host_gb']==cfg['hicache_size']==15
        if arm in (H,G):
            assert cfg['verified_repeat_tokens']==63 and cfg['verified_repeat_gate']=='adaptive' and cfg['verified_repeat_refresh']
            assert bool(cfg.get('hmm_cache_model'))==(arm==H)
        state=read(path/'internal-after.json')[0]
        summary=read(path/'summary.json')
        hw=[s for s in hardware if s.get('approx_measured') and s['arm']==arm]
        assert hw and all(s['device_uuid']=='GPU-17feba9c-90d4-ef38-f190-bb8f18af47ba' for s in hw)
        elapsed=sum(summary['round_latency_s'])
        counter=state.get('verified_decode_stats')
        entry=dict(series_s=elapsed,rounds_s=summary['round_latency_s'],round_mean_s=elapsed/10,sd_s=statistics.stdev(summary['round_latency_s']),
            output_tokens_s=25600/elapsed,cached_tokens=sum(r['cached_tokens'] for r in rows),prompt_tokens=sum(r['prompt_tokens'] for r in rows),
            graph_s=sum(r['graph_s'] for r in rows) if arm.startswith('kvflow') else 0,real_device_host_slots=slots,
            verified=counter,role_hmm=state.get('hmm_cache_stats'),sampled_intervals=len(hw),
            median_sm_mhz=statistics.median(s['sm_mhz'] for s in hw),median_mem_mhz=statistics.median(s['memory_mhz'] for s in hw),
            median_power_w=statistics.median(s['power_w'] for s in hw))
        if counter and counter.get('verified_batches'):
            b,p=counter['verified_batches'],counter['proposed_tokens']
            entry['max_virtual_rows_lower_bound']=1+(p+b-1)//b
            entry['min_batches_exceeding_32_rows']=max(0,(p-31*b+31)//32)
        table[arm]=rows;timing[arm]=entry
    pairs={f'{a} vs {b}':compare(table[a],table[b]) for a,b in itertools.combinations(table,2)}
    output=dict(order=run.ORDER,settings=cfg_common,source_sha256=read(HERE/'design.json')['profile']['sha256'],
                completed=timing,failures=failures,exact_parity=pairs)
    if len(timing)==4:
        t={k:v['series_s'] for k,v in timing.items()}
        output['speedup_vs_gpu']={k:t['gpu']/v for k,v in t.items()}
        output['speedup_vs_kvflow']={k:t['kvflow']/v for k,v in t.items()}
        output['hmm_vs_graph_same_adaptive_decoder']=t[G]/t[H]
    run.write(HERE/'independent-audit.json',output)
    return output


def render(d):
    t=d['completed']
    exact=sum(p['exact']==100 for p in d['exact_parity'].values());total=len(d['exact_parity'])
    speed=d.get('speedup_vs_kvflow',{});paper=d.get('speedup_vs_gpu',{})
    table=[];hardware=[]
    for arm in run.ORDER:
        if arm not in t:
            table.append(f"| {LABELS[arm]} | 未完成 | — | — | — | — |")
            continue
        v=t[arm]
        a=f"{speed[arm]:.4f}×" if arm in speed else '—';b=f"{paper[arm]:.4f}×" if arm in paper else '—'
        table.append(f"| {LABELS[arm]} | {v['series_s']:.3f} | {v['round_mean_s']:.3f} ± {v['sd_s']:.3f} | {a} | {b} | {v['cached_tokens']:,} |")
        hardware.append(f"| {LABELS[arm]} | {v['sampled_intervals']} | {v['median_sm_mhz']:g} | {v['median_mem_mhz']:g} | {v['median_power_w']:.1f} |")
    contrast=(f"固定同一交付版自适应解码器后，HMM 相对图缓存的计时比为 **{d['hmm_vs_graph_same_adaptive_decoder']:.4f}×**。"
              if 'hmm_vs_graph_same_adaptive_decoder' in d else "部分配置未完成，见失败记录。")
    counts=[]
    for arm in (H,G):
        if arm in t:
            v=t[arm];s=v['verified']
            counts.append(f"- {LABELS[arm]}选择 {s.get('lag_proposals',0)} 个 lag 草稿、{s.get('reference_proposals',0)} 个引用草稿，"
                f"实际提交 {s['verified_batches']} 个验证批、{s['proposed_tokens']} 个提议 token，额外提交 {s['extra_tokens']} 个 token。"
                f"临时 KV 槽不足回退 {s.get('no_free_slots',0)} 次。根据这些汇总计数，某次前向至少有 {v['max_virtual_rows_lower_bound']} 行，"
                f"至少 {v['min_batches_exceeding_32_rows']} 批超过 32 行。")
    differences='\n'.join(f"- {k}：{p['exact']}/100 完整匹配，{p['positions']:,}/25,600 位置相同。"
                          for k,p in d['exact_parity'].items() if p['exact']<100)
    errs='\n'.join(f"- {k} 在持久化 {v['persisted_rows']} 条记录后退出，进程返回码 {v['exit_code']}。"
                   for k,v in d['failures'].items())
    if not differences: differences='各完成配置之间的全部比较均逐 token 等同。'
    (HERE/'README.md').write_text(f"""# Figure 4 双分支 4096/256/256 合成工作流

本地按论文规格重建的双分支文件包含 20 个角色模板。每轮按文件保存的分支选择执行 10 个串行阶段，共 10 轮、100 个请求。每个输入由实际选中角色的 4096 个固定 token 加上该阶段保存的 256 个动态 token 构成。每步贪心生成 256 个 token，关闭 EOS 提前终止。四臂各起一个 GPU1 进程、各角色固定前缀预热两次。[源文件和运行顺序](design.json)

| 按实际顺序 | 十轮总秒数 | 十阶段工作流均值 ± 样本标准差，秒 | 相对原 KVFlow | 相对 GPU-only | 匹配前缀 token |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(table)}

{contrast} 相对普通原图的整体结果同时含有验证式解码的影响。总时间从完整工作流执行计时，包含图臂的应用图 HTTP 更新，排除服务启动、固定前缀预热。标准差描述单个进程内的十轮波动。每个配置只有一个独立进程。[逐轮原始时间与所有输出比较](report.json)

共 {exact}/{total} 对完成配置在 100 个请求、25,600 个输出位置上完全相同。独立审计直接解压原始文件并按小端 32 位整数重算所有输入摘要，同时核对角色、顺序及实际停止原因。{differences}
{errs}

{chr(10).join(counts)}

预设入场上限 32，验证提议上限 63；单个验证前向的行数 = 1 + 该批的提议 token 数。以上是实际累计验证计数能证明的下界。选择草稿的计数发生在申请临时槽位之前。所有进程实用 GPU KV 上限 13,920 个槽；层级缓存预算 15 GB（十进制），GPU-only 使用单层 GPU 缓存。GPU1 为 RTX 4090，模型为 Llama-3.1-8B BF16，eager、非 overlap、FlashInfer decode 和 Triton prefill。论文 Figure 4 使用 Qwen2.5-32B/H100；此表是数据形状对应的 8B 本地补充。GPU-only 归一化采用本轮同卡实测分母。[独立输入、容量、计数与逐对位置审计](independent-audit.json)

| 大致计时区间的遥测中位数 | 样本数 | SM MHz | 显存 MHz | 功率 W |
|---|---:|---:|---:|---:|
{chr(10).join(hardware)}

[时间戳、设备 UUID 与遥测](gpu1-hardware.jsonl)
""")
    print({k:round(v['series_s'],3) for k,v in t.items()},exact,total,speed,paper,contrast)


if __name__=='__main__':
    render(audit())
