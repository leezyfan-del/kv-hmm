"""Audit and summarize all returned token positions, clocks, and native batch logging."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def mode_modes(s):
    return ", ".join(f"{a} × {b}" for a,b in s.items())


def analyze(root):
    opts=read(root/'design.json')
    cmp=read(root/'comparison.json')
    arms=opts['order'];ids=opts['measured_rounds']
    metrics={}
    for arm in arms:
        path=root/arm
        shape=read(path/'shape.json')
        rounds=[read(path/f'heldout-{i}-summary.json') for i in ids]
        all_rows=[json.loads(line) for i in ids for line in (path/f'heldout-{i}-requests.jsonl').read_text().splitlines()]
        assert len(all_rows)==40*len(ids) and len({r['rid'] for r in all_rows})==len(all_rows)
        assert len({r['prompt_sha256'] for r in all_rows})==len(all_rows)
        counts=Counter(len(r['output_ids']) for r in all_rows)
        assert counts=={256:len(all_rows)} and all(r['input_tokens']==1280 for r in all_rows)
        group_s=[r['makespan_s'] for r in rounds]
        lane_s=[lane['e2e_s'] for r in rounds for lane in r['workflows']]
        after=read(path/'server-final.json')['internal_states'][0]
        count_prefill=Counter();count_decode=Counter()
        for entry in shape['rounds'].values():
            count_prefill.update(entry['log_prefills']);count_decode.update(entry['sampled_decode'])
        metrics[arm]=dict(total_requests=len(all_rows),output_tokens=256*len(all_rows),
                 elapsed_s=sum(group_s),mean_makespan_s=statistics.mean(group_s),round_clocks=group_s,
                 sample_sd_makespan_s=statistics.stdev(group_s) if len(group_s)>1 else None,
                 mean_workflow_s=statistics.mean(lane_s),median_workflow_s=statistics.median(lane_s),
                 tokens_per_s=256*len(all_rows)/sum(group_s),cached=sum(r['cached_tokens'] for r in all_rows),
                 graph_calls=[r['graph_calls'] for r in rounds],graph_http_s=sum(r['graph_seconds'] for r in rounds),
                 native_prefill_sizes=dict(count_prefill),sampled_decode=dict(count_decode),
                 verified_common_shapes=cmp['arms'][arm]['native_shapes'],
                 peak_inflight=[r['observed_peak_client_inflight'] for r in rounds],
                 role_stats_including_calibration=after.get('hmm_cache_stats',{}))
    lines=['# 图 5 四路并发的形状与输出核验','',
           '单卡 RTX 4090 GPU0；四个独立工作流每轮同时开始，各自完成前一步即进入下一步。真实 HTTP 节奏、角色、缓存预算、长度和原文件保持一致。每臂先预热、校准，再对每个留出文件执行四条完整的十阶段轨迹，记录每次 256 个输出 token。','',
           '| 策略 | 两轮整组耗时（秒） | 平均整组秒数 | 相对同期原版 | 相对同源码有图控制 | 平均工作流秒数 | 输出 token/s | 缓存命中 token |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for arm,m in metrics.items():
        original=(metrics['kvflow-b4']['mean_makespan_s']/m['mean_makespan_s'] if 'kvflow-b4' in metrics else None)
        same=(metrics['graph-b4']['mean_makespan_s']/m['mean_makespan_s'] if 'graph-b4' in metrics else None)
        lines.append('| '+ ' | '.join([arm,', '.join(f'{s:.3f}' for s in m['round_clocks']),f"{m['mean_makespan_s']:.3f}",
                f'{original:.4f}×' if original is not None else '—',f'{same:.4f}×' if same is not None else '—',
                f"{m['mean_workflow_s']:.3f}",f"{m['tokens_per_s']:.2f}",str(m['cached'])])+' |')
    lines.extend(['','以下按同一 rid 检查 role、stage、workflow、完整原始输入序列 SHA、结束原因和每个输出 token。每个输入均为 1024 个固定 token 加原文件中的 256 个动态 token。','',
                  '| 两臂 | 相同输出序列 | 相同 token 位置 | 两臂原生形状均通过 |',
                  '|---|---:|---:|---|'])
    for k,v in cmp['pairs'].items():
        total=metrics[arms[0]]['total_requests']
        lines.append(f"| {k} | {v['unchanged']}/{total} | {v['identical_token_positions']}/{total*256} | {'是' if v['both_layout_checks_pass'] else '否'} |")
    lines.extend(['','每臂的原生 prefill 三元组依次为本次新请求数、新算 token、缓存 token。decode 对由日志采样的真实请求数与是否执行 CUDA graph 组成。各臂的 GPU capture 日志及服务器配置也被独立核对。',''])
    for arm,m in metrics.items():
        lines.append(f"- {arm} 的 prefill 为 `{m['native_prefill_sizes']}`，decode 为 `{m['sampled_decode']}`，每轮客户端在途峰值为 {m['peak_inflight']}。")
    lines.extend(['','相对原版和相对同源码控制的比值均为整组耗时之比。只有逐 token、输入及结束原因全等的配对可解释为这些请求上的等输出加速。历史四路的 GPU-only 使用另一张 GPU 及另一套运行形状，本次未对该配置表述 GPU-only 归一化加速。当前规模是原论文 Llama 64 并发设计的四路子集。','',
                  '[逐案差异与历史同策略比较](comparison.json) · [原始汇总](audit.json) · [条件及复现](../README.md)'])
    first_pairs={}
    for k,v in cmp['pairs'].items():
        if not v['changed']:
            continue
        a,b=k.split(' / ')
        rid=v['changed'][0]['rid']
        records={}
        for name in (a,b):
            allrows=[json.loads(line) for i in ids for line in (root/name/f'heldout-{i}-requests.jsonl').read_text().splitlines()]
            r=next(q for q in allrows if q['rid']==rid)
            ri,stage=r['round_id'],r['stage']
            current=sorted((z for z in allrows if z['round_id']==ri and z['stage']==stage),key=lambda z:z['start_s'])
            sh=read(root/name/'shape.json')['rounds'][str(ri)]
            records[name]=dict(input_sha256=r['prompt_sha256'],cached_tokens=r['cached_tokens'],first_12_ids=r['output_ids'][:12],
                               wall_from_round_start_s=r['start_s'],client_order_same_stage=[z['workflow'] for z in current],
                               issue_s_same_stage=[z['start_s'] for z in current],round_prefills=sh['log_prefills'],
                               sampled_round_decodes=sh['sampled_decode'],peak_inflight=sh['measured_peak_client_inflight'])
        first_pairs[k]=dict(rid=rid,first_different_token=v['changed'][0]['first_different_token'],runs=records)
    if first_pairs:
        lines.extend(['','## 首个分歧的原始记录',''])
        for k,m in first_pairs.items():
            left,right=m['runs'].values();pos=m['first_different_token']
            a=left['first_12_ids'][pos-1] if pos<=12 else '见原始输出'
            b=right['first_12_ids'][pos-1] if pos<=12 else '见原始输出'
            lines.append(f"- {k} 的首条不等请求按 rid 排序为 {m['rid']}，第 {pos} 个输出分别为 {a} 和 {b}。两个运行在该请求均命中 {left['cached_tokens']} token，输入 SHA 一致。同阶段各 lane 的客户端发出顺序为 {left['client_order_same_stage']}、{right['client_order_same_stage']}。")
        lines.extend(['','客户端发出顺序和 GPU 实际工作行的位置是不同的观测。每轮有全部 prefill 形状记录，decode 是原生日志采样。历史与本轮证据仍无法唯一定位首个不同位置的物理页或 kernel。同步批量启动会改变独立工作流的完成时序，其备选脚本未纳入此正式测量。[分歧请求、完整输入 SHA、每轮形状与客户端发出时间](first-differences.json)'])
    (root/'first-differences.json').write_text(json.dumps(first_pairs,indent=2)+'\n')
    (root/'RESULT.md').write_text('\n'.join(lines)+'\n')
    (root/'audit.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path,nargs='?',default=HERE/'three-arm')
    analyze(p.parse_args().directory)
