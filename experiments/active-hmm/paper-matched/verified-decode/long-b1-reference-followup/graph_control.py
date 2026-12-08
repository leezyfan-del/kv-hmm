"""Compare the identical repaired reference verifier under graph and HMM cache management."""
from pathlib import Path
import subprocess
import sys

import check


def main():
    here=check.HERE
    assert check.runner.read(here/'graph-status.json')=={'kvflow-reference-refresh':0}
    subprocess.run([sys.executable,str(check.VERIFIED/'report.py'),here.name],check=True,stdout=subprocess.DEVNULL)
    new=check.runner.read(here/'report.json')
    pairs={}
    name='kvflow-reference-refresh'
    path=here/name
    launch=check.runner.read(path/'launch.json')
    assert launch['source_commit']==check.runner.COMMITS['kvflow-hmm-verify-repair']
    assert launch['environment']['CUDA_VISIBLE_DEVICES']=='1'
    cfg=check.runner.read(path/'server-config.json')
    assert cfg['verified_repeat_refresh'] and cfg['verified_repeat_gate']=='reference'
    assert cfg['verified_repeat_tokens']==31 and not cfg.get('hmm_cache_model')
    time_graph=new['arms'][name]['series_s']
    def records(base):return check.data(base)
    rows=records(path)
    assert len(rows)==100
    controls=dict(check.FILES)
    controls['HMM + reference + refresh']=here/check.ARM
    controls['HMM + adaptive + refresh']=check.VERIFIED/'long-b1-adaptive/hmm-adaptive-refresh'
    for label,directory in controls.items():
        time_base=check.runner.read(directory/'summary.json')['ten_round_series_s']
        diff=[]; n=0
        for x,y in zip(records(directory),rows,strict=True):
            assert all(x[field]==y[field] for field in ('rid','agent','round','stage','prompt_sha256','prompt_tokens','finish_reason'))
            assert len(x['output_ids'])==len(y['output_ids'])==256
            indices=[i for i,(t,u) in enumerate(zip(x['output_ids'],y['output_ids'])) if t!=u]
            n+=256-len(indices)
            if indices: diff.append(dict(rid=x['rid'],first=indices[0],different=len(indices)))
        pairs[label]=dict(graph_reference_speedup=time_base/time_graph,exact_sequences=100-len(diff),exact_positions=n,mismatches=diff)
    hmm=new['arms'][check.ARM]; graph=new['arms'][name]
    exact=pairs['HMM + reference + refresh']
    out=dict(graph_series_s=time_graph,hmm_series_s=hmm['series_s'],hmm_over_graph_same_reference=time_graph/hmm['series_s'],
             graph_verification=graph['verified_decode'],hmm_verification=hmm['verified_decode'],comparisons=pairs)
    check.runner.write(here/'graph-control.json',out)
    report=here/'README.md'
    prior=report.read_text().split('\n## 补充的同解码器图驱动对照\n')[0].rstrip()
    report.write_text(prior+f"""

## 补充的同解码器图驱动对照

后续独立进程在同一 GPU1、相同冻结提交 470096a 和同一引用预测器及验证器上将 agent 缓存管理切回应用图。原图加引用验证耗时 **{time_graph:.3f} 秒**，为普通原图 KVFlow 的 **{pairs['原图 KVFlow']['graph_reference_speedup']:.4f}×**、GPU-only 的 **{pairs['GPU-only']['graph_reference_speedup']:.4f}×**。图+引用和 HMM+引用相比完整输出相同 {exact['exact_sequences']}/100，位置相同 {exact['exact_positions']:,}/25,600；直接速度比为 **{out['hmm_over_graph_same_reference']:.4f}×**。这项对照表明请求内双状态引用验证也能为应用图驱动的缓存带来收益。双方各运行一次。[同解码器对照、真实计数与全量对账](graph-control.json)
""")
    print(out)


if __name__=='__main__':
    main()
