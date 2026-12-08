"""Compile TML's fixed GEMM for SM89 offline, or probe shape sensitivity on an assigned GPU."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import triton
from vendor.tml_ops import matmul_kernel_persistent, matmul_persistent


HERE = Path(__file__).resolve().parent
SM89_OPTIN_SHARED_BYTES = 101376
DEFAULT_TILE = (128, 128, 64, 8, 3, 8)


def launch_config(tile, sms):
    m, n, k, group, stages, warps = tile
    return dict(BLOCK_SIZE_M=m, BLOCK_SIZE_N=n, BLOCK_SIZE_K=k, GROUP_SIZE_M=group, NUM_SMS=sms,
                A_LARGE=False, B_LARGE=False, C_LARGE=False, HAS_BIAS=False), dict(num_stages=stages, num_warps=warps)


def offline():
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    target = GPUTarget("cuda", 89, 32)
    result = []
    for tile in (DEFAULT_TILE,):
        constants, options = launch_config(tile,128)
        signature = {name: ("constexpr" if name in constants else "*bf16" if name in {"a_ptr","b_ptr","c_ptr","bias_ptr"} else "i32")
                     for name in matmul_kernel_persistent.arg_names}
        code = triton.compile(ASTSource(matmul_kernel_persistent,signature,constants),target=target,options=options)
        result.append(dict(tile=tile,sm=89,triton_version=triton.__version__,
                           shared_bytes=code.metadata.shared,fits=code.metadata.shared<=SM89_OPTIN_SHARED_BYTES,
                           cubin_bytes=len(code.asm["cubin"]),cubin_sha256=hashlib.sha256(code.asm["cubin"]).hexdigest(),
                           has_bf16_tensorcore="bf16" in code.asm["ptx"] and "mma.sync" in code.asm["ptx"]))
    assert result[-1]["fits"] and result[-1]["has_bf16_tensorcore"]
    return result


def diagnostic(model):
    """A single fixed synthetic activation row, real layer/vocabulary weights, unrelated co-batch rows."""
    from safetensors import safe_open
    index = json.loads((model/"model.safetensors.index.json").read_text())["weight_map"]
    keys = ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.down_proj.weight", "lm_head.weight"]
    events = []
    for name in keys:
        with safe_open(str(model/index[name]),framework="pt",device="cpu") as f:
            w = f.get_tensor(name).to("cuda")
        assert w.dtype == torch.bfloat16
        gen = torch.Generator(device="cpu").manual_seed(713)
        x = torch.randn(129,w.shape[1],generator=gen,dtype=torch.float32).bfloat16().cuda()
        for method,op in (("aten",torch.mm),("tml_fixed",matmul_persistent)):
            reference = op(x[:1],w.T)[0].clone()
            for m in (1,2,8,15,16,31,64,129):
                for row in sorted({0,m//2,m-1}):
                    xx = x[:m].clone()
                    xx[row] = x[0]
                    got = op(xx,w.T)[row]
                    events.append(dict(weight=name,method=method,batch=m,row=row,equal=torch.equal(got,reference),
                                       unequal_features=(got!=reference).sum().item(),
                                       max_abs=(got.float()-reference.float()).abs().max().item(),
                                       top1=int(got.argmax()),reference_top1=int(reference.argmax())))
        del w,x
    return events


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["compile","gpu"])
    p.add_argument("--model",type=Path,default=HERE.parents[4]/"models/Meta-Llama-3.1-8B")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    result = offline() if args.mode=="compile" else diagnostic(args.model)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
