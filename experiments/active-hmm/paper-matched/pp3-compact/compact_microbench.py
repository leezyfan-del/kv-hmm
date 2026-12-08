"""Replay the recorded 3,100 decode layouts through the two CPU wire encoders."""
import importlib.util
import json
from pathlib import Path
import pickle
import statistics
import time

here=Path(__file__).resolve().parent
project=here.parents[3]

def load(name):
    path=project/'runtime'/name/'python/sglang/srt/hmm_shadow/pipeline.py'
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def encode_cases(module,inputs,compact):
    messages=payloads=payload_bytes=0
    for prev,layout in inputs:
        if compact:
            packet=module.request_packet([],layout,prev,is_decode=True)
        else:
            packet=module.request_packet([],layout)
        if isinstance(packet,int):
            decoded=packet
            messages+=1
        else:
            data=pickle.dumps(packet)
            decoded=pickle.loads(data)
            messages+=2
            payloads+=1
            payload_bytes+=len(data)
        _,expected=module.unpack_packet(decoded)
        if compact:
            module.verify_batch(1,expected,layout,prev)
        else:
            module.verify_batch(1,expected,layout)
    return dict(header_and_payload_messages_one_hop=messages,payload_sends_one_hop=payloads,pickled_bytes_one_hop=payload_bytes)

def main():
    inputs=[]
    for row in map(json.loads,(here.parent/'pp3/series-10240/hmm/requests.jsonl').open()):
        n=row['prompt_tokens'];rid=row['rid'];out=row['output_ids']
        prev=(1,rid,n,(n-32,32),0,None,4096,None,None)
        for pos,token in enumerate(out[:-1],1):
            layout=(2,rid,n+pos,None,pos,token,4096,None,None)
            inputs.append((prev,layout));prev=layout
    # These mode integers are synthetic enum sentinels; only equality of all
    # fields matters to the encoder. All rids, token IDs and positions are real.
    old=load('kvflow-hmm-pp3');new=load('kvflow-hmm-pp3-compact')
    result={'recorded_decodes':len(inputs),'inter_stage_hops':2,
            'scope':'Simulated empty request queue and one slot per invocation. CPU encoding, pickle round-trip and full logical validation; excludes GPU and interconnect time.'}
    elapsed={'full':[],'compact':[]}
    for i in range(12):
        for label,module,flag in ([('full',old,False),('compact',new,True)] if i%2==0 else [('compact',new,True),('full',old,False)]):
            start=time.perf_counter_ns()
            counts=encode_cases(module,inputs,flag)
            clock=time.perf_counter_ns()-start
            elapsed[label].append(clock/len(inputs))
            result[label]=counts
    for k,v in elapsed.items():
        result[k]['median_wall_ns_per_decode']=statistics.median(v)
    assert result['full']['payload_sends_one_hop']-result['compact']['payload_sends_one_hop']==3000
    (here/'compact-microbench.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':
    main()
