"""Audit each saved model generation and quantify forced and emergent token-prefix overlap."""
import json
from statistics import mean,median
from transformers import AutoTokenizer
from generate import *


def summaries(values):
    s=sorted(values)
    return dict(n=len(s),min=s[0],p25=s[(len(s)-1)//4],median=median(s),p95=s[(len(s)*95-1)//100],
                max=s[-1],mean=mean(s),sum=sum(s))


def lcp(a,b):
    return next((j for j,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))


def prefix_stats(tokens):
    seq=sorted(tokens)
    adj=[lcp(a,b) for a,b in zip(seq[:-1],seq[1:])]
    nearest=[max(x,y) for x,y in zip([0,*adj],[*adj,0],strict=True)]
    return dict(lengths=summaries(list(map(len,seq))),deepest_overlap_with_another_agent=summaries(nearest),
                sum_tokens=sum(map(len,seq)),unique_radix_slots=sum(map(len,seq))-sum(adj),
                entire_collection_shared_tokens=lcp(seq[0],seq[-1]),
                distinct_sequences=len({tuple(x) for x in seq}))


def audit():
    selection=prepare()
    cfg=json.loads((HERE/"generation-config.json").read_text())
    manifest=json.loads((HERE/"generated-manifest.json").read_text())
    raw=(HERE/"generated.jsonl").read_bytes()
    assert digest(raw)==manifest["generated_sha256"]
    assert digest((HERE/"generation-config.json").read_bytes())==manifest["generation_config_sha256"]
    rows=[json.loads(l) for l in raw.splitlines()]
    assert len(rows)==len({r["template_id"] for r in rows})==512
    assert raw==b"".join((HERE/"batches"/f"{b:02}.jsonl").read_bytes() for b in range(32))
    qwen=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    llama=AutoTokenizer.from_pretrained(ROOT/"models/Meta-Llama-3.1-8B",local_files_only=True)
    finishes={};full=[];generated=[];headers=[]
    for i,(r,expected) in enumerate(zip(rows,selection,strict=True)):
        assert all(expected[k]==r[k] for k in expected)
        assert r["generation_batch"]==i//BATCH and r["generation_batch_seed"]==GENERATE_SEED+i//BATCH
        s=qwen.apply_chat_template(messages(r),enable_thinking=False,add_generation_prompt=True,tokenize=False)
        assert r["generator_input_sha256"]==digest(s.encode())
        assert qwen.encode(s,add_special_tokens=False)==r["generation_input_ids"]
        ids=r["generation_output_ids"]
        assert len(ids)<=PARAMS["max_new_tokens"] and r["generation_output_ids_sha256"]==digest(json.dumps(ids,separators=(",",":")).encode())
        assert qwen.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()==r["generated_text"]
        assert r["generated_text_sha256"]==digest(r["generated_text"].encode())
        assert r["fixed_header"]==APP_HEADER+r["target"]+"\n"
        assert r["fixed_prompt"]==r["fixed_header"]+r["generated_text"]+QUESTION_TAG
        assert r["fixed_prompt_sha256"]==digest(r["fixed_prompt"].encode())
        if r["generation_finish"]=="eos":assert ids[-1] in cfg["eos_token_ids"]
        else:assert r["generation_finish"]=="length" and len(ids)==PARAMS["max_new_tokens"]
        finishes[r["generation_finish"]]=finishes.get(r["generation_finish"],0)+1
        full.append(llama.encode(r["fixed_prompt"],add_special_tokens=True))
        generated.append(llama.encode(r["generated_text"],add_special_tokens=False))
        headers.append(llama.encode(r["fixed_header"],add_special_tokens=True))
    result=dict(templates=512,instances=128,roles=STAGES,generated_jsonl_sha256=digest(raw),
        stops=finishes,model_output_tokens=summaries([len(r["generation_output_ids"]) for r in rows]),
        llama_fixed_prompts_with_bos=prefix_stats(full),llama_generated_text_without_header_or_bos=prefix_stats(generated),
        supplied_stage_header_lengths=summaries(list(map(len,headers))),
        token_definitions="Nearest other prompt is the largest token LCP with any other member of the 512 templates. Static-prefix measurements include Llama BOS. LLM-only segments exclude the forced application/stage header and BOS. Exact token boundaries of full measured requests are audited separately.")
    immutable(HERE/"generated-audit.json",as_json(result))
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":audit()
