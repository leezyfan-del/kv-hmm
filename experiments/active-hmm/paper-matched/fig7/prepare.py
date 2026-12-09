"""Reconstruct the provenance of 72 natural HTTP requests and freeze the 16-lane subset."""
import hashlib
import importlib.util
import json
from pathlib import Path

import yaml
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EXP = HERE.parents[1]
PEER = EXP/'peer'
DATA = ROOT/'datasets/peer'
MODEL = ROOT/'models/Meta-Llama-3.1-8B'
COHORTS = (PEER, PEER/'keep-tails/fresh-015-020', EXP/'confirmed-boundary/peer-021-026')
ROLES = ('planning','executing','expressing','reviewing')
FIELDS = ('rid','workflow_id','agent','stage','finqa_line','question','prompt','input_ids',
          'prompt_sha256','output_text','output_ids','finish_reason')

def digest(content):
    return hashlib.sha256(content).hexdigest()

def frozen(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f'Existing freeze differs from verified sources: {path}')
    else:
        with path.open('xb') as stream:
            stream.write(content)

def prepare():
    spec=importlib.util.spec_from_file_location('peer_original_renderer', PEER/'run.py')
    original=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    manifest=json.loads((DATA/'manifest.json').read_text())
    assets={x['path']:x for x in manifest['files']}
    checked={}
    templates={}
    for f in ['v20240704/FinQA.jsonl', *(f'templates/{role}.yaml' for role in ROLES)]:
        data=(DATA/f).read_bytes()
        assert digest(data)==assets[f]['sha256']
        checked[f]=digest(data)
        if f.startswith('templates/'):
            args=yaml.safe_load(data)
            templates[Path(f).stem]='\n\n'.join(args[k].rstrip() for k in ('introduction','target','instruction'))
    lines=(DATA/'v20240704/FinQA.jsonl').read_bytes().splitlines(keepends=True)
    assert len(lines)==100
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    all_rows=[]
    source={}
    for folder in COHORTS:
        copies=[]
        for arm in ['01-kvflow','02-hmm']:
            file=folder/arm/'client/requests.jsonl'
            source[str(file.relative_to(ROOT))]=digest(file.read_bytes())
            copies.append([json.loads(l) for l in file.read_text().splitlines()])
        assert len(copies[0])==len(copies[1])==24
        for a,b in zip(*copies,strict=True):
            assert all(a[k]==b[k] for k in FIELDS), a['rid']
            all_rows.append({k:a[k] for k in FIELDS})
    assert len(all_rows)==len({r['rid'] for r in all_rows})==72
    assert [r['finqa_line'] for r in all_rows]==[n for n in range(9,27) for _ in ROLES]
    seen_owners=set()
    for start in range(0,len(all_rows),4):
        seq=all_rows[start:start+4]
        question_line=lines[seq[0]['finqa_line']-1]
        question=json.loads(question_line)['text']
        owner=seq[0]['workflow_id']
        assert owner not in seen_owners
        seen_owners.add(owner)
        outputs={}
        for stage,(role,row) in enumerate(zip(ROLES,seq,strict=True)):
            assert row['stage']==stage and row['agent']==role and row['workflow_id']==owner
            assert row['question']==question and row['finqa_line']==seq[0]['finqa_line']
            assert row['rid']==f'{owner}-{role}'
            expected=original.render(templates[role],role,question,outputs)
            assert row['prompt']==expected
            assert row['input_ids']==tokenizer.encode(expected,add_special_tokens=True)
            assert digest(json.dumps(row['input_ids']).encode())==row['prompt_sha256']
            assert tokenizer.decode(row['output_ids'],skip_special_tokens=True,
                         clean_up_tokenization_spaces=False)==row['output_text']
            assert 0<len(row['output_ids'])<=64
            outputs[role]=row['output_text']
            row['question_line_sha256']=digest(question_line)
    assert len(seen_owners)==18
    selected=all_rows[:16*4]
    assert [r['finqa_line'] for r in selected[::4]]==list(range(9,25))
    encode=lambda rows: ''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows).encode()
    all_bytes,measured=encode(all_rows),encode(selected)
    frozen(HERE/'all-18.jsonl',all_bytes)
    frozen(HERE/'measured-16.jsonl',measured)
    train=PEER/'train/client/requests.jsonl'
    policy=PEER/'peer-agent.json'
    used=sorted({json.loads(s)['finqa_line'] for s in train.read_text().splitlines()})
    assert used==list(range(1,9))
    assert digest(train.read_bytes())==json.loads(policy.read_text())['metadata']['training_http_log_sha256']
    out=dict(dataset_repository=manifest['repository'],dataset_revision=manifest['revision'],source_file_sha256=checked,
        renderer_sha256=digest((PEER/'run.py').read_bytes()),paired_input_output_sources=source,roles=ROLES,
        tokenizer={k:digest((MODEL/k).read_bytes()) for k in ('tokenizer.json','tokenizer_config.json')},
        natural_questions=18,natural_requests=72,natural_finqa_lines=list(range(9,27)),
        all_18_sha256=digest(all_bytes),measured_16_sha256=digest(measured),measured_lines=list(range(9,25)),
        reserved_unused_lines=[25,26],workflow_count=16,measured_requests=64,
        measured_input_tokens=sum(len(r['input_ids']) for r in selected),reference_output_tokens=sum(len(r['output_ids']) for r in selected),
        largest_request_including_max_output=max(len(r['input_ids'])+64 for r in selected),
        worst_case_simultaneous_private_prompt_plus_output_tokens=sum(
            max(len(r['input_ids'])+64 for r in selected[i:i+4]) for i in range(0,64,4)),
        train_lines=used,role_model_sha256=digest(policy.read_bytes()),role_training_log_sha256=digest(train.read_bytes()),
        decoding={'temperature':0,'max_new_tokens':64,'ignore_eos':False},
        scope='Local 8B Llama, 16 distinct FinQA items, four original AgentUniverse role templates, date frozen to 2024-07-04, no retrieval. Prompts include natural earlier role completions from the archived 8B run. This is fixed-input replay of those runs; fresh replies do not alter later archived prompts. The paper used LLM-instantiated roles/instructions and H100 at Qwen 16 or Llama 128; its prompts and request traces were not published here.')
    frozen(HERE/'manifest.json',(json.dumps(out,ensure_ascii=False,indent=2)+'\n').encode())
    return out

if __name__=='__main__':
    print(json.dumps(prepare(),ensure_ascii=False,indent=2))
