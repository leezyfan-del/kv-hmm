"""Run one-factor, natural BF16 experiments on an explicitly assigned GPU."""
import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("original_parity",HERE.parent/"run.py")
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

# Two factors: GEMM implementation and decode backend. 'triton-auto' to 'triton-one'
# isolates the split planner without changing attention backend or accumulation flags.
def run(device,gemm,attention,order,start):
    graph=base.ROOT/"runtime/kvflow-ab-baseline"
    hmm=base.ROOT/"runtime/kvflow-hmm-confirmed"
    if gemm=="fixed":
        from stage import git
        manifest=json.loads((HERE/"staged.json").read_text())
        graph,hmm=(HERE/"worktrees"/name for name in ("graph","hmm"))
        for path,name in ((graph,"graph"),(hmm,"hmm")):
            assert git(path,"rev-parse","HEAD")==manifest[name]["staged"]
    flags=[] if attention=="flashinfer" else ["--decode-attention-backend","triton"]
    env={}
    if attention=="triton-one":
        flags+=["--triton-attention-num-kv-splits","1"]
        env={"SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS":"true"}
    else:
        # Prevent parent shell settings leaking into the auto split control.
        env={"SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS":"false"}
    profile=f"bf16-{gemm}-{attention}"
    base.HERE=HERE
    base.PROFILES[profile]=(["--dtype","bfloat16",*flags],env)
    args=SimpleNamespace(device=device,baseline=graph,candidate=hmm)
    for i,arm in enumerate(order,start):
        base.trial(args,profile,arm,i)
        folder=HERE/"runs"/profile/f"{i:02}-{arm}"
        cfg=json.loads((folder/"server-config.json").read_text())
        assert cfg["dtype"]=="bfloat16" and cfg["prefill_attention_backend"]=="triton"
        assert cfg["decode_attention_backend"]==("flashinfer" if attention=="flashinfer" else "triton")
        assert cfg["triton_attention_reduce_in_fp32"] is False
        if attention=="triton-one":
            assert cfg["triton_attention_num_kv_splits"]==1


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    p.add_argument("--gemm",required=True,choices=["aten","fixed"])
    p.add_argument("--attention",required=True,choices=["flashinfer","triton-auto","triton-one"])
    p.add_argument("--order",choices=["kvflow","hmm"],nargs="+",default=["kvflow","hmm","hmm","kvflow"])
    p.add_argument("--start",type=int,default=1)
    args=p.parse_args()
    run(args.device,args.gemm,args.attention,args.order,args.start)
