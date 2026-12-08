"""Verify H2D scatter correctness, then time the actual KVFlow kernels."""
import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from sglang.srt.mem_cache.memory_pool_host import MHATokenToKVPoolHost
from sgl_kernel.kvcacheio import transfer_kv_per_layer

torch.manual_seed(92)
tokens, layers, head_width = 2304, 32, 1024
host = torch.empty((2,layers,tokens,head_width), dtype=torch.bfloat16, pin_memory=True)
host.copy_(torch.rand_like(host).mul_(10))
gpu = torch.empty_like(host, device="cuda")
def ptrs(t):
    return torch.tensor([r.data_ptr() for r in t], device="cuda", dtype=torch.uint64)
hp = SimpleNamespace(k_data_ptrs=ptrs(host[0]), v_data_ptrs=ptrs(host[1]), layer_num=layers, token_stride_size=head_width*2)
hp.supports_short_load = lambda: MHATokenToKVPoolHost.supports_short_load(hp)
dp = SimpleNamespace(k_data_ptrs=ptrs(gpu[0]), v_data_ptrs=ptrs(gpu[1]))
results = []
permutation = torch.randperm(tokens)
for count in (1,4,8,32,128,512,2048):
    h = permutation[:count]
    d = permutation[-count:].flip([0])
    src,dst=h.cuda(),d.cuda()
    for method in ('per_layer','bulk'):
        gpu.fill_(-1)
        def run():
            if method == 'per_layer' or count > 128:
                for i in range(layers):
                    transfer_kv_per_layer(src_k=host[0,i], src_v=host[1,i], dst_k=gpu[0,i], dst_v=gpu[1,i], src_indices=src,dst_indices=dst,item_size=head_width*2)
                    torch.cuda.current_stream().synchronize()
            else:
                MHATokenToKVPoolHost.load_to_device_all_layer(hp,dp,src,dst)
                torch.cuda.current_stream().synchronize()
        for _ in range(4): run()
        # Verify every layer and both K,V, plus untouched destination slots.
        expected=torch.full_like(host,-1); expected[:,:,d,:]=host[:,:,h,:]
        assert torch.equal(gpu.cpu(),expected), (method,count)
        ms=[]
        for _ in range(17):
            t=time.perf_counter_ns();run();ms.append((time.perf_counter_ns()-t)/1e6)
        results.append(dict(tokens=count,method=method,bytes=count*head_width*layers*4,ms=statistics.median(ms),spans_ms=ms))
        print(count,method,results[-1]['ms'],flush=True)
Path(__file__).with_name('transfer-final.json').write_text(json.dumps(results,indent=2)+'\n')
