"""Verify H2D scatter correctness, then time the actual KVFlow kernels."""
import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from sglang.srt.mem_cache.memory_pool_host import MHATokenToKVPoolHost
from sgl_kernel.kvcacheio import transfer_kv_all_layer,transfer_kv_direct

torch.manual_seed(92)
tokens, layers, head_width = 2304, 32, 1024
host = torch.empty((2,layers,tokens,head_width), dtype=torch.bfloat16, pin_memory=True)
host.copy_(torch.rand_like(host).mul_(10))
gpu = torch.empty_like(host, device="cuda")
def ptrs(t):
    return torch.tensor([r.data_ptr() for r in t], device="cuda", dtype=torch.uint64)
hp = SimpleNamespace(k_data_ptrs=ptrs(host[0]), v_data_ptrs=ptrs(host[1]), layer_num=layers, token_stride_size=head_width*2)
dp = SimpleNamespace(k_data_ptrs=ptrs(gpu[0]), v_data_ptrs=ptrs(gpu[1]))
results = []
permutation = torch.randperm(tokens)
for count in (1,4,32,128,512,2048):
    h = permutation[:count]
    d = permutation[-count:].flip([0])
    src,dst=h.cuda(),d.cuda()
    for method,tile in [('tile',128),('tile',256),('tile',512),('direct',2048)]:
        if method=='direct':
            h=torch.arange(count); d=torch.arange(100,100+count);src,dst=h.cuda(),d.cuda()
        gpu.fill_(-1)
        parts=2048//tile
        offsets=torch.arange(parts,device='cuda')
        def run():
            if method == 'direct':
                transfer_kv_direct(list(host[0])+list(host[1]),list(gpu[0])+list(gpu[1]),h,d,1)
            else:
                src2=(src[:,None]*parts+offsets).reshape(-1) if parts>1 else src
                dst2=(dst[:,None]*parts+offsets).reshape(-1) if parts>1 else dst
                transfer_kv_all_layer(hp.k_data_ptrs,dp.k_data_ptrs,hp.v_data_ptrs,dp.v_data_ptrs,src2,dst2,tile,layers,block_quota=16)
            torch.cuda.current_stream().synchronize()
        for _ in range(4): run()
        # Verify every layer and both K,V, plus untouched destination slots.
        expected=torch.full_like(host,-1); expected[:,:,d,:]=host[:,:,h,:]
        assert torch.equal(gpu.cpu(),expected), (method,count)
        ms=[]
        for _ in range(17):
            t=time.perf_counter_ns();run();ms.append((time.perf_counter_ns()-t)/1e6)
        results.append(dict(tokens=count,method=f'{method}-{tile}',bytes=count*head_width*layers*4,ms=statistics.median(ms),spans_ms=ms))
        print(count,method,tile,results[-1]['ms'],flush=True)
Path(__file__).with_name('tile-transfer.json').write_text(json.dumps(results,indent=2)+'\n')
