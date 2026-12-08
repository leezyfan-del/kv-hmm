"""CPU-only test for source isolation, 128/16-lane causal rendering, graph state and frozen-token integrity."""
from collections import Counter
import importlib.util
import tempfile
from types import SimpleNamespace
from pathlib import Path
import threading

from transformers import AutoTokenizer
from workflows import *


def run():
    spec=importlib.util.spec_from_file_location("template_generator",DATA/"generate.py")
    generator=importlib.util.module_from_spec(spec);spec.loader.exec_module(generator)
    rows,source=generator.select()
    assert generator.jsonl(rows)==(DATA/"selection.jsonl").read_bytes()
    assert set(source["source_sha256"])=={"README.upstream.md",*(f"templates/{r}.yaml" for r in ROLES)}
    qwen=AutoTokenizer.from_pretrained(ROOT/"models/Qwen3-8B",local_files_only=True)
    inputs=[qwen.apply_chat_template(generator.messages(r),tokenize=True,enable_thinking=False,add_generation_prompt=True) for r in rows]
    assert len(inputs)==512 and max(map(len,inputs))+generator.PARAMS["max_new_tokens"]<1536
    # Isolated stand-ins test scheduling and rendering without publishing any synthetic output as a generated dataset.
    tmp={}
    for r in rows:
        fixed=generator.APP_HEADER+r["target"]+"\nCPU test {literal} "+r["template_id"]+generator.QUESTION_TAG
        tmp[r["instance"],r["role"]]=dict(**r,fixed_prompt=fixed,fixed_prompt_sha256=old.digest(fixed.encode()))
    results=[]
    for n,name in [(128,"Meta-Llama-3.1-8B"),(16,"Qwen2.5-32B")]:
        tok=AutoTokenizer.from_pretrained(ROOT/"models"/name,local_files_only=True)
        real=instances(n);cal=instances(n,True)
        assert {r["workflow_id"] for r in cal}.isdisjoint(r["workflow_id"] for r in real)
        assert {r["question"] for r in cal}.isdisjoint(r["question"] for r in real)
        class Transport:
            # Hold planning responses until all n independent lanes actually reach the mock server.
            initial=threading.Barrier(n,timeout=70)
            received_graphs=[]
            def __enter__(self):return self
            def __exit__(self,*_):pass
            def post(self,url,json,timeout):
                if url.endswith("/v1/update"):
                    assert len(json["agent_data"])==n*4
                    assert len({x for a in json["timestep_data"].values() for x in a})==n*4
                    Transport.received_graphs.append(tuple(json["agent_data"].values()))
                    obj={"status":"success"}
                else:
                    if json["agent_id"].endswith("-planning"):self.initial.wait()
                    output=[100+len(json["input_ids"])%200]
                    obj={"output_ids":output,"meta_info":dict(id=json["rid"],prompt_tokens=len(json["input_ids"]),completion_tokens=1,
                        finish_reason=dict(type="length",length=1),cached_tokens=0)}
                return SimpleNamespace(raise_for_status=lambda:None,json=lambda:obj)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"test.jsonl"
            obs,s=run_lanes("mock",real,tmp,tok,"kvflow",transport=Transport)
            path.write_bytes(serializable(obs))
            frozen,_=frozen_rows(path,real,tmp,tok,64)
            replay,v=run_lanes("mock",real,tmp,tok,"hmm",frozen=frozen,transport=Transport)
            assert serializable(obs)==serializable(replay)
            assert s["concurrent_inflight_http_peak"]==v["concurrent_inflight_http_peak"]==n
            assert s["graph_updates"]==4*n+1 and v["graph_updates"]==0
            assert Transport.received_graphs[0].count(0)==n and set(Transport.received_graphs[-1])=={5}
            corrupt=[dict(r) for r in obs];corrupt[-1]["input_ids"]=[0];path.write_bytes(serializable(corrupt))
            try:frozen_rows(path,real,tmp,tok,64)
            except AssertionError:pass
            else:raise AssertionError("corrupt frozen token accepted")
            results.append(dict(lanes=n,model_tokenizer=name,requests=len(obs),http_peak=n,distinct_agents=len({r["agent"] for r in obs}),
                                graph_updates=s["graph_updates"],natural_vs_frozen_exact=True,corrupt_input_rejected=True))
    choices=Counter((r["role"],r["domain_index"],r["instruction_index"]) for r in rows)
    data=dict(mock_transport=True,generated_templates_used=False,generator_reads_questions=False,generator_choices=len(rows),
              unique_role_instruction_pairs=len(choices),menu_counts={s:len(source["menus"][s]["instructions"]) for s in ROLES},
              generator_input_tokens=dict(min=min(map(len,inputs)),max=max(map(len,inputs))),
              selection_sha256=old.digest((DATA/"selection.jsonl").read_bytes()),checks=results)
    old.dump(HERE/"cpu-preflight.json",data)
    print(json.dumps(data,ensure_ascii=False))


if __name__=="__main__":run()
