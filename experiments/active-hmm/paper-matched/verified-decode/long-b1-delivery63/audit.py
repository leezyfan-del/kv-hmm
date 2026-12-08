"""Check full 63-token virtual verification with physical admission 32 and compute evidence bounds."""
import itertools
import json
from pathlib import Path
import statistics
import subprocess
import sys


HERE = Path(__file__).resolve().parent
VERIFIED = HERE.parent
CTL = VERIFIED/'long-b1-reverse'
NAMES = ['hmm-adaptive-refresh','kvflow-adaptive-refresh']
SOURCE = 'c97fc50b9fa01a24f488b80db6ca5bd957a4d84c'
MODES = {
    'HMM63': HERE/NAMES[0], '图63': HERE/NAMES[1],
    '原图普通解码': CTL/'kvflow', 'GPU-only': CTL/'gpu',
    'HMM31 (40cec2c)': VERIFIED/'long-b1-adaptive/hmm-adaptive-refresh',
    'HMM+period31': CTL/'hmm-period-refresh',
}


def read(path):
    return json.loads(path.read_text())


def records(path):
    return [json.loads(s) for s in (path/'requests.jsonl').read_text().splitlines()]


def main():
    subprocess.run([sys.executable,str(VERIFIED/'report.py'),HERE.name],check=True,stdout=subprocess.DEVNULL)
    cfgs={}; traces={}; times={}
    keys=('model_path','dtype','context_length','max_total_tokens','chunked_prefill_size','page_size','max_running_requests',
          'disable_overlap_schedule','disable_cuda_graph','tp_size','pp_size','attention_backend','decode_attention_backend',
          'prefill_attention_backend','sampling_backend','random_seed','mem_fraction_static')
    for mode,path in MODES.items():
        cfg=read(path/'server-config.json')
        cfgs[mode]={k:cfg[k] for k in keys}
        assert all(v==cfgs[mode] for v in cfgs.values())
        launch=read(path/'launch.json')
        assert launch['environment']['CUDA_VISIBLE_DEVICES']=='1'
        times[mode]=read(path/'summary.json')['ten_round_series_s']
        traces[mode]=records(path)
        assert len(traces[mode])==100
    assert cfgs['HMM63']['max_running_requests']==32
    widths={}
    for mode in ('HMM63','图63'):
        path=MODES[mode]
        cfg=read(path/'server-config.json')
        assert cfg['verified_repeat_tokens']==63 and cfg['verified_repeat_gate']=='adaptive' and cfg['verified_repeat_refresh']
        assert cfg['max_total_tokens']==13920 and cfg['hicache_size']==12 and cfg['enable_hierarchical_cache']
        assert read(path/'launch.json')['source_commit']==SOURCE
        assert cfg.get('hmm_cache_model') if mode=='HMM63' else not cfg.get('hmm_cache_model')
        state=read(path/'internal-after.json')[0]
        counter=state['verified_decode_stats']
        proposed,batches=counter['proposed_tokens'],counter['verified_batches']
        assert batches>0 and proposed<=63*batches
        # Each submitted tensor has 1+d_i rows, 1<=d_i<=63; these bounds require no guessed distribution.
        peak_lower=1+(proposed+batches-1)//batches
        extra_above=proposed-31*batches
        exceeded_lower=max(0,(extra_above+31)//32)
        widths[mode]=dict(proposed_tokens=proposed,completed_verified_batches=batches,mean_virtual_rows=1+proposed/batches,
                          maximum_virtual_rows_at_least=peak_lower,maximum_virtual_rows_at_most=64,
                          at_least_this_many_batches_over_admission=exceeded_lower,verifier=counter,
                          matched_prefix_tokens=sum(x['cached_tokens'] for x in traces[mode]),
                          physical_admission=cfg['max_running_requests'])
    all_pairs={}
    for a,b in itertools.combinations(MODES,2):
        diffs=[];equal=0
        for x,y in zip(traces[a],traces[b],strict=True):
            assert all(x[field]==y[field] for field in ('rid','agent','round','stage','prompt_sha256','prompt_tokens','finish_reason'))
            assert len(x['output_ids'])==len(y['output_ids'])==256
            diff=[i for i,(t,u) in enumerate(zip(x['output_ids'],y['output_ids'])) if t!=u]
            equal+=256-len(diff)
            if diff:diffs.append({'rid':x['rid'],'first_offset':diff[0],'differing_ids':len(diff)})
        all_pairs[f'{a} / {b}']=dict(exact_sequences=100-len(diffs),matched_positions=equal,mismatches=diffs)
    result=dict(settings=cfgs['HMM63'],wall_s=times,wide_arms=widths,all_pairs=all_pairs,
        wide_hmm_vs_gpu=times['GPU-only']/times['HMM63'],wide_graph_vs_gpu=times['GPU-only']/times['图63'],
        wide_hmm_vs_native_kvflow=times['原图普通解码']/times['HMM63'],wide_graph_vs_native_kvflow=times['原图普通解码']/times['图63'],
        same_decoder_hmm_over_graph=times['图63']/times['HMM63'],hmm_wide_over_width31=times['HMM31 (40cec2c)']/times['HMM63'])
    (HERE/'comparison.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    stat_table=[]; parity=[]
    for m,title in [('HMM63','HMM 缓存'),('图63','原图缓存')]:
        w=widths[m];s=times[m]
        stat_table.append(f"| {title} | {s:.3f} | {times['原图普通解码']/s:.4f}× | {times['GPU-only']/s:.4f}× | {w['completed_verified_batches']} | {w['proposed_tokens']} | {w['mean_virtual_rows']:.3f} | ≥{w['maximum_virtual_rows_at_least']} | ≥{w['at_least_this_many_batches_over_admission']} |")
        for other in ('原图普通解码','GPU-only','HMM31 (40cec2c)'):
            pair=all_pairs[f'{m} / {other}']
            parity.append(f"| {title} vs {other} | {pair['exact_sequences']}/100 | {pair['matched_positions']:,}/25,600 |")
    sp=all_pairs['HMM63 / 图63']
    (HERE/'README.md').write_text(f"""# 真实 admission=32、验证宽度 63 的统一交付版

同一张 RTX 4090 GPU1 上，固定提交 c97fc50，分别用图外 HMM 与原应用图管理缓存。每个进程回放 4096/256/256 单分支本地重建文件的全部 100 个请求（十个十阶段工作流）。两臂都使用相同的九状态 lag HMM、引用后备提议器、目标模型验证和 KV 刷新；准入上限 32、GPU KV 13,920 槽、主机 KV 12 GB、单序列贪心、BF16 与先前原图/GPU-only 基准一致。虚拟行共享同一真实请求的页表。同一时刻客户端只发送该工作流当前阶段的一个请求。[实验设置](design.json) · [实际启动与服务配置](report.json)

| 缓存策略 | 十轮秒数 | 相对原图普通解码 | 相对 GPU-only | 验证批次 B | 提议 token P | 平均虚拟行数 | 某批行数下界 | 超过 32 行的批次数下界 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(stat_table)}

HMM 缓存臂的草稿选择计数为 {widths['HMM63']['verifier']['lag_proposals']} 次 lag 与 {widths['HMM63']['verifier']['reference_proposals']} 次引用，额外提交 {widths['HMM63']['verifier']['extra_tokens']} 个 token；图缓存臂相应为 {widths['图63']['verifier']['lag_proposals']}、{widths['图63']['verifier']['reference_proposals']} 和 {widths['图63']['verifier']['extra_tokens']}。图缓存臂有 {widths['图63']['verifier'].get('no_free_slots',0)} 次申请临时 KV 槽失败回退，HMM 缓存臂为 {widths['HMM63']['verifier'].get('no_free_slots',0)} 次。选择草稿发生在申请槽位前，所以选择计数可大于成功执行的验证批次数。两臂均匹配 {widths['HMM63']['matched_prefix_tokens']:,} 个前缀 token。

已完成验证批的累积提议数是 P。含 d 个提议的 batch 在本实现中执行 d+1 行。故最大行数至少是 1+⌈P/B⌉；已知每批最多 63 个提议，每个超过 32 行的批至多比 31 个提议多 32 个，从而超过 32 行的批至少有 ⌈max(P−31B,0)/32⌉ 个。单 GPU 日志未单独提供精确最大行数或虚拟批次直方图，表中给出可从实际提交计数证明的下界。[验证器实现](../../../../../runtime/kvflow-hmm-delivery/python/sglang/srt/hmm_shadow/verified_decode.py) · [全部实测计数](comparison.json)

两臂互相核验为 {sp['exact_sequences']}/100 个完整序列、{sp['matched_positions']:,}/25,600 个位置相同；同一宽验证器下 HMM 相对图缓存的速度为 **{result['same_decoder_hmm_over_graph']:.4f}×**。HMM 宽 63 相对上一次 40cec2c 宽 31 的同策略 HMM 为 {result['hmm_wide_over_width31']:.4f}×。宽度和冻结代码版本都发生变化，每个新臂只有一个独立进程。与未验证原图的速度包含解码算法收益，无法全部归因于缓存预测。

| 逐请求输入与停止原因相等后的输出比较 | 完整序列相同 | 输出位置相同 |
| --- | ---: | ---: |
{chr(10).join(parity)}

[全部对账与首个分歧位置](comparison.json) · [同协议 GPU-only 和原图普通解码](../long-b1-reverse/README.md)
""")
    print(times,widths,sp,result['same_decoder_hmm_over_graph'])


if __name__=='__main__':
    main()
