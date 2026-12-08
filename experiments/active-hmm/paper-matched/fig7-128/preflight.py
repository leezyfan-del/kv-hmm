"""CPU-only corpus audit and in-memory transport regression for all 128 real lane definitions."""
import tempfile
from collections import Counter
from types import SimpleNamespace as NS

from workload import *


def smoke():
    cohort,train,templates,sources=assets();tok=tokenizer()
    assert [r['finqa_line'] for r in cohort]==list(range(1,101))+list(range(1,29))
    assert len({r['workflow_id'] for r in cohort})==128 and len({r['question'] for r in cohort})==100
    p0=[renderer.render(templates['planning'],'planning',r['question'],{}) for r in cohort]
    sizes=[len(tok.encode(p,add_special_tokens=True)) for p in p0]
    model_config=json.loads((MODEL/'config.json').read_text())
    kv_bp_token=2*model_config['num_hidden_layers']*model_config['num_key_value_heads']*(model_config['hidden_size']//model_config['num_attention_heads'])*2
    result=dict(questions=100,instances=128,corpus_file_language='English questions with Chinese role prompts',
        repeats={str(k):v for k,v in Counter(r['finqa_line'] for r in cohort).items() if v>1},
        sources=sources,precomputed_first_prompts_sha256=digest(('\n'.join(p0)).encode()),
        first_prompt_tokens=dict(min=min(sizes),max=max(sizes),sum=sum(sizes)),
        token_pool=TOKENS,kv_bytes_per_token=kv_bp_token,device_kv_bytes=TOKENS*kv_bp_token,physical_request_cap=128,host_decimal_gb=HOST,
        calibration_training_questions=TRAIN_QUESTIONS,source_sha256=digest((MODEL/'tokenizer.json').read_bytes()))
    class Transport:
        gate=threading.Barrier(128,timeout=90)
        def __enter__(self):return self
        def __exit__(self,*_):pass
        def post(self,url,json,timeout):
            if url.endswith('/v1/update'):return NS(raise_for_status=lambda:None,json=lambda:{'status':'success'})
            if json['agent_id']=='planning':self.gate.wait()
            meta=dict(id=json['rid'],prompt_tokens=len(json['input_ids']),completion_tokens=2,cached_tokens=0,
                      finish_reason=dict(type='stop',matched=128001))
            return NS(raise_for_status=lambda:None,json=lambda:dict(output_ids=[791,128001],meta_info=meta))
    natural,ns=run_lanes('memory:',cohort,templates,tok,'kvflow',transport=Transport)
    assert ns['concurrent_inflight_http_peak']==128 and ns['graph_updates']>0
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/'frozen'
        immutable(path,b''.join(capture_line(r) for r in natural))
        frozen,sha=read_frozen(path,cohort,templates,tok)
        fresh,fs=run_lanes('memory:',cohort,templates,tok,'hmm',frozen,transport=Transport)
        assert all(capture_line(x)==capture_line(y) for x,y in zip(natural,fresh,strict=True))
        assert fs['concurrent_inflight_http_peak']==128 and fs['graph_updates']==0
        bad=path.read_bytes().replace(b'"stage":0',b'"stage":3',1);path.write_bytes(bad)
        try:read_frozen(path,cohort,templates,tok)
        except AssertionError:pass
        else:raise AssertionError('corrupt downstream input accepted')
    result['mock_transport_only']=dict(canonical_requests=len(natural),replay_requests=len(fresh),
        cpu_lanes_overlapping=128,all_inputs_and_outputs_equal=True,corrupted_trace_rejected=True,
        mock_latency_excluded=True)
    dump(HERE/'cpu-manifest.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('sources','calibration_training_questions','repeats')},indent=2))

if __name__=='__main__':smoke()
