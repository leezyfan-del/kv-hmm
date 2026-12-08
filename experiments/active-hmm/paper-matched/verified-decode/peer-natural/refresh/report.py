"""Summarize native PEER recovery and independent same-input checks."""
from pathlib import Path
import argparse
import importlib.util
import json

here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("natural_report",here.parent/'report.py')
natural=importlib.util.module_from_spec(spec)
spec.loader.exec_module(natural)


def rd(path):
    return json.loads(path.read_text())


def arm(path):
    rows=[json.loads(line) for line in (path/'requests.jsonl').read_text().splitlines()]
    summary=rd(path/'summary.json')
    for s,t in zip(rows,rows[1:]):
        if t['stage']:
            assert t['predecessor']==s['rid'] and s['output_text'] and s['output_text'] in t['prompt']
    assert len(rows)==24
    return rows,dict(elapsed_s=summary['elapsed_s'],eos_count=summary['finish_counts'].get('stop',0),
          finished_length=summary['finish_counts'].get('length',0),output_tokens=summary['output_tokens'],
          output_tokens_per_s=summary['output_tokens']/summary['elapsed_s'],prompt_tokens=summary['prompt_tokens'],
          graph_updates=summary['graph_updates'],cached_tokens=summary['cached_tokens'],
          stats=summary['verified_decode_stats'],role_stats=summary['hmm_cache_stats'])


def analyze(series):
    root=here/series
    old=here.parent/'heldout'
    results={}
    lines=['# 自然 PEER 引用验证和临界 KV 重算','',
           '同一张 RTX 4090、同一 BF16 模型运行四角色自然文本级联，每问题四步。完整协议沿用初测。模型遇到边际分数小于 1 的普通单行决策且已有虚拟行写入时，重建该请求的私有 KV 后缀。计时包括保真的重建与回滚，也包含有图版本实际每步同步图更新。','',
           '| FinQA 行 | 策略 | 秒 | 相对同数据原版 | 命中 token | 输出 token/s | EOS/长度停止 | 重建次数/位置 | 回滚 token | 原版逐 token 相同请求 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for cohort in ['27-32','33-38']:
        d=root/cohort
        arms=({'kvflow':old/'kvflow','hmm-reference':old/'hmm-reference','kvflow-reference':old/'kvflow-reference',
               'hmm-refresh':d/'hmm-refresh','kvflow-refresh':d/'kvflow-refresh'} if cohort=='27-32' else
              {'kvflow':d/'kvflow','hmm-refresh':d/'hmm-refresh'})
        if not all((p/'summary.json').exists() for p in arms.values()):
            continue
        rows={};stats={};pairs={}
        for name,path in arms.items():rows[name],stats[name]=arm(path)
        for name,v in rows.items():
            if name!='kvflow':pairs[name]=natural.compare(rows['kvflow'],v)
        if 'kvflow-refresh' in rows:
            matched_refresh=natural.compare(rows['kvflow-refresh'],rows['hmm-refresh'])
        else: matched_refresh=None
        for name,m in stats.items():
            eq=24 if name=='kvflow' else pairs[name]['identical_output_sequences']
            v=m['stats'];ratio=stats['kvflow']['elapsed_s']/m['elapsed_s']
            lines.append(f"| {cohort} | {name} | {m['elapsed_s']:.4f} | {ratio:.4f}× | {m['cached_tokens']} | {m['output_tokens_per_s']:.2f} | {m['eos_count']}/{m['finished_length']} | {v.get('serial_refreshes',0)}/{v.get('refreshed_positions',0)} | {v.get('rolled_back_tokens',0)} | {eq}/24 |")
        results[cohort]=dict(arms=stats,paired_with_graph=pairs,paired_with_graph_same_decoder=matched_refresh)
    lines.extend(['','27–32 的原版和两臂初版引用验证复用同一份先前 GPU0 原始记录；临界重算两臂独立新启服务。该组六题用于机制诊断，也用于检查最早三个分歧是否恢复。未看过的 33–38 题只有在前一组两个修复臂均与原始有图 KVFlow 完全一致后才启用。每个策略、每份文件只测一个完整系列。',''])
    for cohort, result in results.items():
        rec=result['paired_with_graph']['hmm-refresh'];n=rec['identical_output_sequences']
        lines.append(f"{cohort} 无图修复与同题有图原版完全相同的输入 {rec['identical_prompt_and_ids']}/24、输出 {n}/24、结束原因 {rec['identical_finish']}/24、逐位置输出 {rec['matching_positions']}/{rec['compared_positions']}。")
        if n<24:lines.append("该比较存在不同生成行为，耗时比无法作为等价加速。")
        if 'kvflow-refresh' in result['arms']:
            graph=result['arms']['kvflow-refresh']['elapsed_s']
            hmm=result['arms']['hmm-refresh']['elapsed_s']
            eq=result['paired_with_graph_same_decoder']['identical_output_sequences']
            lines.append(f"同一解码器控制中，有图/无图耗时 {graph:.4f}/{hmm:.4f} 秒 = {graph/hmm:.4f}×，两个策略之间 {eq}/24 个输出完全相同。此比较隔离角色缓存和图控制路径，前面的原版比较同时包含了解码方式变化。")
        lines.append('')
    lines.extend(['逐 token 等价性仅覆盖实际测过的题目、权重和内核设置。临界阈值 1 来自实现，未提供任意输入上的舍入误差界。公开 FinQA 和角色模板用于重建流水线，模型输出由本机真实运行产生。',''])
    lines.append('[逐请求比较与原始计数](result.json) · [未修复分歧诊断](../diagnostic/RESULT.md) · [冻源复现实验](run.py)')
    (here/'RESULT.md').write_text('\n'.join(lines)+'\n')
    (here/'result.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--series',default='measured')
    analyze(p.parse_args().series)
