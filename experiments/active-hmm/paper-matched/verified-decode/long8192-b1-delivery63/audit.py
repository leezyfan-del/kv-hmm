"""Derive the four-arm 8192/256/256 single-branch comparison from raw HTTP rows."""
from pathlib import Path
from itertools import combinations,zip_longest
import hashlib
import json
import re
from statistics import mean

HERE=Path(__file__).resolve().parent
ORDER=('hmm-adaptive-refresh','kvflow','kvflow-adaptive-refresh','gpu')
NAME={'gpu':'SGLang GPU-only','kvflow':'原图 KVFlow','kvflow-adaptive-refresh':'原图加相同验证式解码','hmm-adaptive-refresh':'无图 HMM 加验证式解码'}
SOURCE='c97fc50b9fa01a24f488b80db6ca5bd957a4d84c'
def read(p): return json.loads(p.read_text())


def main():
    arms={};rows={};trace=None
    for arm in ORDER:
        folder=HERE/arm
        if not (folder/'summary.json').is_file():continue
        spec=read(folder/'spec.json');s=read(folder/'summary.json');cfg=read(folder/'server-config.json')
        telemetry=read(folder/'internal-after.json')[0]
        launch=read(folder/'launch.json')
        assert cfg['max_total_tokens']==spec['gpu_slots']==26208 and cfg['context_length']==8736
        assert cfg['max_running_requests']==spec['admission']==32 and cfg['tp_size']==cfg['pp_size']==1
        assert cfg['dtype']=='bfloat16' and cfg['disable_cuda_graph'] and cfg['disable_overlap_schedule']
        assert spec['host_gb']==(0 if arm=='gpu' else 15) and cfg['enable_hierarchical_cache']==(arm!='gpu')
        if arm.endswith('refresh'):
            assert launch['source_commit']==SOURCE and cfg['verified_repeat_gate']=='adaptive'
            assert cfg['verified_repeat_refresh'] and cfg['verified_repeat_tokens']==63
        else: assert launch['source_commit']=='1224da8efbd4c75ee84d20815ac171ccb25939d8'
        if arm.startswith('hmm'):
            assert cfg['hmm_cache_model'] and cfg['hmm_cache_prefix_lookahead'] and cfg['hmm_cache_host_lookahead']
        trace=trace or spec['source_jsonl_sha256']
        assert spec['source_jsonl_sha256']==trace and spec['profile']['profile']=='fig4-8192-256-b1'
        log=(folder/'server.log').read_text(errors='replace')
        device=re.findall(r'KV Cache is allocated. #tokens: (\d+)',log)
        host=re.findall(r'device size: (\d+), host size: (\d+)',log)
        assert device==['26208'] and (host==[] if arm=='gpu' else host==[('26208','114440')])
        assert 'Traceback (most recent call last)' not in log
        a=[json.loads(l) for l in (folder/'requests.jsonl').read_text().splitlines()]
        assert len(a)==len({r['rid'] for r in a})==100
        assert all(len(r['output_ids'])==256 and r['prompt_tokens']==8448 for r in a)
        assert all(r['finish_reason']=={'type':'length','length':256} for r in a)
        assert s['graph_updates']==(100 if arm.startswith('kvflow') else 0)
        assert len(s['round_latency_s'])==10 and s['generated_tokens']==25600
        arms[arm]=dict(time_s=s['ten_round_series_s'],round_s=s['round_latency_s'],
                       first_s=s['round_latency_s'][0],warm_mean_s=mean(s['round_latency_s'][1:]),
                       cached=s['cached_tokens'],graph_updates=s['graph_updates'],device_slots=int(device[0]),
                       host_slots=int(host[0][1]) if host else 0,backend=launch['source_commit'],
                       decoder=telemetry.get('verified_decode_stats'),hmm=telemetry.get('hmm_cache_stats'))
        rows[arm]=a
    pairs={}
    for x,y in combinations(arms,2):
        good=pos=0;bad=[]
        for a,b in zip(rows[x],rows[y],strict=True):
            assert all(a[k]==b[k] for k in ('rid','round','stage','agent','prompt_sha256','prompt_tokens','finish_reason'))
            eq=[aa==bb for aa,bb in zip(a['output_ids'],b['output_ids'],strict=True)]
            good+=all(eq);pos+=sum(eq)
            if not all(eq):bad.append(dict(rid=a['rid'],first_difference_0based=eq.index(False)))
        pairs[x+'/'+y]=dict(identical_requests=good,total_requests=100,identical_token_positions=pos,total_token_positions=25600,mismatches=bad)
    for arm,oo in arms.items():
        if 'kvflow' in arms:oo['kvflow_time_over_arm']=arms['kvflow']['time_s']/oo['time_s']
        if 'gpu' in arms:oo['gpu_time_over_arm']=arms['gpu']['time_s']/oo['time_s']
    result=dict(order=list(ORDER),dataset_sha256=trace,arms=arms,pairs=pairs,complete=(len(arms)==4),
                all_pairs_exact=bool(pairs) and all(x['identical_requests']==100 and x['identical_token_positions']==25600 for x in pairs.values()))
    failed=HERE/'kvflow/failure.json'
    if failed.exists():
        marker=read(failed)
        original=[json.loads(line) for line in (HERE/'kvflow/requests.jsonl').read_text().splitlines()]
        assert len(original)==marker['durable_full_output_records']==90
        result['incomplete_original']={key:marker[key] for key in ('real_completed_http_200','durable_full_output_records','failed_rid','allocation_error')}
        result['incomplete_original']['known_exact_against']={}
        for arm,current in rows.items():
            checked=zip(original,current[:len(original)],strict=True)
            result['incomplete_original']['known_exact_against'][arm]=sum(
                all(a[key]==b[key] for key in ('rid','stage','round','agent','prompt_sha256','prompt_tokens','output_ids','finish_reason'))
                for a,b in checked)
    if all(x in arms for x in ('hmm-adaptive-refresh','kvflow-adaptive-refresh')):
        result['shared_decoder_graph_time_over_hmm']=arms['kvflow-adaptive-refresh']['time_s']/arms['hmm-adaptive-refresh']['time_s']
    (HERE/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    if len(arms)==4 or (failed.exists() and len(arms)==3):
        table_rows=[]
        for arm in ORDER:
            v=arms.get(arm)
            if v is None:
                table_rows.append(f"| {NAME[arm]} | 第100条设备KV耗尽 | — | — | — |")
            else:
                table_rows.append(f"| {NAME[arm]} | {v['time_s']:.3f} | {v['first_s']:.3f} | {v['warm_mean_s']:.3f} | {v['gpu_time_over_arm']:.3f}× |")
        table='\n'.join(table_rows)
        nsame=sum(x['identical_requests']==100 and x['identical_token_positions']==25600 for x in pairs.values())
        info=f"""# Llama‑3.1‑8B，8192/256/256 单分支

同一张 RTX 4090 顺序运行 4 个服务进程，每臂独立尝试一次十轮系列，每轮十个串行真实请求，固定前缀 8,192、动态输入 256、输出 256。完成十轮的各臂两两核验了所有 RID 的输入 SHA、角色、阶段、停止原因和 25,600 个输出位置，完全一致的配对共 {nsame}/{len(pairs)}。原论文图 4 使用 Qwen2.5‑32B/H100，本表为本地 Llama 8B 补充形状。

| 配置（实测顺序） | 10轮总秒数 | 首轮秒数 | 其余9轮平均秒数 | GPU-only / 本臂 |
|---|---:|---:|---:|---:|
{table}

在相同宽度 63 的验证式解码下，有图 / 无图的十轮总耗时比为 {result['shared_decoder_graph_time_over_hmm']:.3f}×。两种优化臂都从 c97fc50 冻结源码运行。所有臂的服务准入上限为 32，实际为单工作流、单真实请求在途。设备 KV 池均为 26,208 个 token，分层臂均用 15 GB 十进制 host 缓存（114,440 个 token）。本地冻结轨迹解压 SHA-256 为 {trace}。各臂在独立进程内共享十轮状态。

原图 KVFlow 第十轮第十个请求解码时，设备 KV 分配器可用槽位为零，回收器忽略 holding 后也找不到可逐出叶。前 99 次生成返回了 HTTP 200。原回放器逐轮落盘，前 90 个请求保有完整输出，第十轮前九次的输出 ID 无法从服务器日志恢复。原图十轮总耗时及任何以它为分母的加速率均缺失。[原图失败计数、RID 清单及容量估算](kvflow/failure.json)

[逐轮时间、解码计数、冻结提交及所有配对](audit.json) · [跨臂和原始轨迹核对](report.json)
"""
        (HERE/'RESULT.md').write_text(info)
    print({k:round(v['time_s'],3) for k,v in arms.items()},result['all_pairs_exact'])

if __name__=='__main__':main()
