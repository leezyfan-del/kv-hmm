"""Natural concurrent parity and independent, short BF16 numerical controls."""
from pathlib import Path
from itertools import combinations
import json
import statistics
from collections import Counter

HERE=Path(__file__).resolve().parent
FIG7=HERE.parent/'fig7'

def read(path):
    return json.loads(path.read_text())

def rows(path):
    return {r['rid']:r for r in map(json.loads,path.read_text().splitlines())}

def natural(path,only_pair=False):
    dirs=sorted(d for d in path.glob('*') if (d/'summary.json').is_file() and d.name.endswith(('kvflow','hmm')))
    if len(dirs)<2:return None
    groups={}
    all_data={}
    by_arm={'kvflow':[],'hmm':[]}
    for d in dirs:
        summary=read(d/'summary.json')
        cfg=read(d/'server-config.json')
        all_data[d.name]=rows(d/'requests.jsonl')
        groups[d.name]=dict(arm=summary['arm'],makespan_s=summary['group_makespan_s'],mean_lane_s=summary['mean_workflow_completion_s'],
             archived_exact=summary['outputs_equal_archived'],total_output_tokens=summary['sum_generated_tokens'],
             cached_tokens=summary['cached_tokens'],peak_http=summary['peak_client_inflight'],
             logged_peak_decode=summary['logged_max_decode_batch'],dtype=cfg['dtype'],recorded_source_commit=read(d/'launch.json')['source_commit'])
        assert groups[d.name]['peak_http']==16 and len(all_data[d.name])==64
        by_arm[summary['arm']].append(summary)
    common=set(next(iter(all_data.values())))
    assert all(set(r)==common for r in all_data.values())
    pairs={}
    stable=set(common)
    for left,right in combinations(all_data,2):
        bad=[]
        for rid in common:
            a,b=all_data[left][rid],all_data[right][rid]
            assert all(a[k]==b[k] for k in ('rid','agent','workflow_id','finqa_line','stage','prompt_sha256'))
            if a['output_ids']!=b['output_ids'] or a['finish_reason']!=b['finish_reason']:
                stable.discard(rid)
                t=next((i for i,(x,y) in enumerate(zip(a['output_ids'],b['output_ids'])) if x!=y),
                         min(len(a['output_ids']),len(b['output_ids'])))
                bad.append(dict(rid=rid,cache=[a['cached_tokens'],b['cached_tokens']],first_divergence_0based=t))
        pairs[left+'/'+right]=dict(exact=64-len(bad),differences=sorted(bad,key=lambda d:d['rid']))
    means={arm:statistics.mean(r['group_makespan_s'] for r in scores) for arm,scores in by_arm.items()}
    return dict(runs=groups,pairs=pairs,same_all_processes=len(stable),means_s=means,
                graph_over_hmm_makespan=means['kvflow']/means['hmm'])

def main():
    results={'original-bf16':natural(FIG7/'runs-8b')}
    for d in sorted((HERE/'runs').iterdir()):
        out=natural(d)
        if out:results[d.name]=out
    original={a:rows(FIG7/'runs-8b'/n/'requests.jsonl') for a,n in [('kvflow','02-kvflow'),('hmm','03-hmm')]}
    archived=rows(FIG7/'measured-16.jsonl')
    cross={}
    for profile in (HERE/'runs').glob('*'):
        if profile.name not in results: continue
        for n,run in results[profile.name]['runs'].items():
            observed=rows(profile/n/'requests.jsonl')
            counts={}
            for title,ref in [('original_bf16_same_arm_natural',original[run['arm']]),('archived_bf16_serial',archived)]:
                diff=[rid for rid,x in observed.items() if x['output_ids']!=ref[rid]['output_ids'] or x['finish_reason']!=ref[rid]['finish_reason']]
                counts[title]=dict(exact=64-len(diff),different_rids=sorted(diff))
            cross[profile.name+'/'+n]=counts
    probes=read(HERE/'bf16-probe/reproducible.json')
    prior=read(FIG7/'manifest.json')
    data=dict(input_sha256=prior['measured_16_sha256'],natural=results,cross_precision_and_protocol_checks=cross,bf16_diagnostic=probes)
    (HERE/'comparison.json').write_text(json.dumps(data,indent=2)+'\n')
    page=['# 16 工作流 PEER 数值一致性验证','',
          '各自然并发组回放同一份受冻结的 64 个 FinQA 角色请求，工作流在收到上一步响应后立即发送下一步。'
          '计时包含 KVFlow 图更新。每一对中的两臂共享数值设置、设备、模型权重文件和缓存预算。','',
          '| 设置 | 独立进程数 | 所有进程同序列同停止 | KVFlow 组用时均值（秒） | HMM 组用时均值（秒） | KVFlow / HMM |',
          '|---|---:|---:|---:|---:|---:|']
    for name,v in results.items():
        page.append(f"| {name} | {len(v['runs'])} | {v['same_all_processes']}/64 | {v['means_s']['kvflow']:.3f} | "
                    f"{v['means_s']['hmm']:.3f} | {v['graph_over_hmm_makespan']:.3f}× |")
    page.extend(['','FP16 从同一 BF16 权重文件转换，输出语义与原 BF16 串行记录的偏差另行统计。'
                 'static 使用 Triton 解码、一个固定 KV 分片和其 FP32 归约选项。warm 在计时前发送四个仅根据训练题推得的'
                 '角色公共前缀，各附一个与测试无关的尾 token，使用独立 bootstrap 角色名，测量不变。'
                 '规划、执行、表达、审查的公共前缀分别为 344、212、342、212 个 token。','',
                 '在未修改的原 BF16 KVFlow 上，固定同一条表达请求（FinQA 第 15 题）、贪心、最多 6 个生成 token，'
                 '单发时把实际命中从 344 改成 353，会把第 3 个输出从 EOS 128001 变为 1432。起点 353 时两个候选'
                 '在单发条件下返回相同 logprob。保持实际命中 353，把这道题与另外 15 道真实表达请求组成同步波次，'
                 '第 3 个输出又变为 EOS。上述每种条件均重复两次。这里的同步波次只用于诊断，不能代替上表的自然工作流。'
                 '结果表明缓存起点和批组成均可改变同一原版模型的贪心结果，无法据此唯一归因原自然回放的每个差异。','',
                 '[全部逐对结果](comparison.json) · [原 BF16 独立探针](bf16-probe/reproducible.json) · '
                 '[每次调用的 top-5 与调度批形状](bf16-probe/observations.json) · [冻结工作负载](../fig7/manifest.json)',''])
    page.extend(['## 预热配置与原 BF16 输出交叉核对','',
                 '| FP16 静态预热运行 | 与原 BF16 同臂自然并发全等 | 与原 BF16 串行归档全等 |',
                 '|---|---:|---:|'])
    for trial, counts in cross.items():
        if trial.startswith('fp16-static-warm/'):
            page.append(f"| {trial.split('/')[-1]} | {counts['original_bf16_same_arm_natural']['exact']}/64 | "
                        f"{counts['archived_bf16_serial']['exact']}/64 |")
    if 'fp16-static-warm' in results:
        page.extend(['','所有 FP16 静态预热进程的逐对核对。',''])
        for names, case in results['fp16-static-warm']['pairs'].items():
            page.append(f"- {names} 的完整输出及停止原因相同 {case['exact']}/64。")
    warm=results.get('fp16-static-warm')
    if warm is not None and len(warm['runs'])==4:
        first=warm['pairs']['01-kvflow/02-hmm']['exact']
        reverse=warm['pairs']['03-hmm/04-kvflow']['exact']
        page.extend(['',f"首对 {first}/64、反序 {reverse}/64。此配置只在一个完整自然并发对照中实现逐 token 全等。"
                     "四个独立进程均输出 3,970 个 token；同总长度无法保证同一内容。"])
    page.append('')
    (HERE/'report.md').write_text('\n'.join(page))
if __name__=='__main__':main()
