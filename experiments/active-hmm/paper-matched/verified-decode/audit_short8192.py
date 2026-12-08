"""Audit both short-output 8192-prefix four-arm traces on the same physical GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics

from report import summarize
from unified_results import audit

HERE=Path(__file__).resolve().parent
NAMES={'gpu':'GPU-only','kvflow':'原图 KVFlow','hmm-adaptive-refresh':'HMM 与自适应验证解码','kvflow-adaptive-refresh':'原图与相同验证解码'}
SHORT={'gpu':'gpu','kvflow':'kvflow','hmm-adaptive-refresh':'hmm','kvflow-adaptive-refresh':'graph'}


def render(cohort,profile):
    d=HERE/cohort
    read=lambda f:json.loads(f.read_text())
    spec=read(d/'design.json')
    order=spec.get('arm_order',spec.get('order'))
    assert len(order)==4 and set(order)==set(NAMES)
    cleaned=audit(profile,cohort,cohort)
    assert set(cleaned['arms'])==set(SHORT.values()) and cleaned['device']==0 and cleaned['gpu_slots']==24864
    summarize(cohort)
    raw=read(d/'report.json')
    verified={}
    for mode in order:
        arm=d/mode;source=(arm/'server.log').read_text(errors='replace')
        cfg=read(arm/'server-config.json');launch=read(arm/'launch.json')
        assert launch['environment']['CUDA_VISIBLE_DEVICES']=='0' and str(cfg['dtype'])=='bfloat16'
        assert cfg['max_total_num_tokens']==24864 and cfg['context_length']==8288 and cfg['max_running_requests']==32
        assert bool(cfg['enable_hierarchical_cache'])==(mode!='gpu')
        if mode!='gpu':
            slots=tuple(map(int,re.search(r'device size: (\d+), host size: (\d+)',source).groups()))
            assert slots==(24864,int(cleaned['host_decimal_gb']*10**9//131072))
        counts=raw['arms'][mode]
        assert counts['requests']==100 and counts['tokens']==3200
        verified[mode]=dict(physical_gpu=launch['environment']['CUDA_VISIBLE_DEVICES'],
            cuda_admission=cfg['max_running_requests'],gpu_kv_slots=cfg['max_total_num_tokens'],
            host_kv_slots=0 if mode=='gpu' else slots[1],verification=counts['verified_decode'])
    training=HERE.parent/'fig4/training'
    n=raw['settings']['profile']['branches']
    policy=training/f'b{n}.model.json'
    roles=training/f'b{n}.jsonl'
    metadata=read(policy)['metadata']
    assert metadata['test_files_read'] is False and metadata['training_sha256']==hashlib.sha256(roles.read_bytes()).hexdigest()
    assert Path(read(d/'hmm-adaptive-refresh/server-config.json')['hmm_cache_model']).resolve()==policy.resolve()
    cleaned['role_hmm']=dict(sha256=hashlib.sha256(policy.read_bytes()).hexdigest(), training=metadata)
    cleaned['verified_configuration']=verified
    (d/'independent-audit.json').write_text(json.dumps(cleaned,indent=2)+'\n')
    data=cleaned['arms'];pair=cleaned['pairs']
    rows=['| 策略（实际执行顺序） | 十轮总秒数 | 单次工作流均值 ± 标准差（秒） | 输出 token/s | HTTP 累计命中 token |',
          '|---|---:|---:|---:|---:|']
    for name in order:
        lab=SHORT[name];x=data[lab];val=x['seconds']
        rows.append(f"| {NAMES[name]} | {val:.3f} | {statistics.mean(x['round_s']):.3f} ± {statistics.stdev(x['round_s']):.3f} | {3200/val:.1f} | {raw['arms'][name]['cached']:,} |")
    def ratio(a,b):
        e=pair.get(f'{a}/{b}') or pair[f'{b}/{a}']
        speed=data[a]['seconds']/data[b]['seconds']
        return f'{speed:.4f}×（{e["identical"]}/100 请求输出全等）'
    proof=[f'- {k} 对的 {v["identical"]}/100 个请求输出完全相同，逐位置相同 {v["positions"]}/3200。' for k,v in pair.items()]
    dec=[]
    for n in ['hmm-adaptive-refresh','kvflow-adaptive-refresh']:
        v=verified[n]['verification'] or {}
        dec.append(f'- {NAMES[n]}完成 {v.get("verified_batches",0)} 个验证批，共提议 {v.get("proposed_tokens",0)} 个 token，额外提交 {v.get("extra_tokens",0)} 个。')
    p=raw['settings']['profile']
    text=[f'# 图 4 单卡 {p["fixed_tokens"]}/{p["dynamic_tokens"]}/{p["new_tokens"]}，{p["branches"]} 分支','',
        f'在 RTX 4090 GPU0 串行运行四个独立服务进程，各用 Meta-Llama-3.1-8B BF16 回放同一份已冻结的本地文件。每进程对各角色固定前缀预热两次，再计完整十轮、每轮十阶段的工作流，包含图臂的 100 次 HTTP 更新。所有臂共同使用上下文 8288、24864 个 GPU KV token 槽和 admission 32。三个分层缓存臂各分配 {cleaned["host_decimal_gb"]} 十进制 GB 主机池，两种自适应验证解码均启用宽度 63 和临界 KV 重算。论文采用 Qwen2.5-32B 和 H100。[输入与执行登记](design.json)','',
        *rows,'',f'组合 HMM 相对原有图 KVFlow 耗时比为 **{ratio("kvflow","hmm")}**，相对 GPU-only 为 {ratio("gpu","hmm")}。两臂同用自适应验证解码时，HMM 相对有图缓存为 **{ratio("graph","hmm")}**。每臂仅一个完整系列，表中标准差来自这十轮工作流。','',
        *dec,'',f'此处的角色 HMM 用同一生成器的 32 个独立训练种子生成 320 条十阶段角色序列，共 3200 个观测，拟合每角色两个隐状态。训练文件及模型 SHA 已核验。','',
        '四个进程逐项回对文件中的 100 个完整输入、提示 SHA、角色与顺序。每个请求由长度限制结束并产生 32 个 token。六个配对的全部偏离及首次 token 位置均保存在独立审计中。','',*proof,'',
        '[各轮、每臂和各配对核验](report.json) · [原始日志和输出文件 SHA 审计](independent-audit.json)']
    (d/'README.md').write_text('\n'.join(text)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('branch',type=int,choices=(1,2));b=p.parse_args().branch
    render(f'short8192-b{b}-delivery63',f'fig4-8192-32-b{b}')
