"""Create 512 versioned PEER agent prompts without reading questions, answers or serving traces."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re

import yaml


HERE = Path(__file__).resolve().parent
DATA = HERE.parent
ROOT = DATA.parents[1]
MODEL = ROOT / "models/Qwen3-8B"
STAGES = ("planning", "executing", "expressing", "reviewing")
NAMES = ("规划员", "分析员", "撰稿人", "评审员")
DOMAINS = ("信息查询", "一般金融问答", "报告解读", "标的分析", "策略建议", "重大事件解读", "宏观分析", "市场分析", "政策解读")
SEED = 20250704
GENERATE_SEED = 74052025
BATCH = 16
APP_HEADER = "你是金融问答工作流中的智能助手。请用中文完成当前阶段的任务。\n"
QUESTION_TAG = "\n\n用户的问题：\n"
PARAMS = dict(max_new_tokens=224, do_sample=True, temperature=0.75, top_p=0.9, top_k=20)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def jsonl(rows):
    return b"".join((json.dumps(x, ensure_ascii=False, separators=(",", ":"))+"\n").encode() for x in rows)


def immutable(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Existing artifact differs: {path}")
        return
    tmp = path.with_suffix(path.suffix+".tmp")
    with tmp.open("xb") as out:
        out.write(raw)
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def as_json(x):
    return (json.dumps(x, indent=2, ensure_ascii=False)+"\n").encode()


def select():
    manifest = json.loads((DATA/"manifest.json").read_text())
    files = {r["path"]:r["sha256"] for r in manifest["files"]}
    menus = {}
    hashes = {}
    for role in STAGES:
        path = f"templates/{role}.yaml"
        raw = (DATA/path).read_bytes()
        assert digest(raw) == files[path]
        hashes[path] = digest(raw)
        obj = yaml.safe_load(raw)
        instructions = [re.sub(r"^(?:\d+[.、]\s*|-\s+)", "", line.strip())
                        for line in obj["instruction"].splitlines() if re.match(r"^(?:\d+[.、]\s*|-\s+)",line.strip())]
        assert len(instructions) >= 2 and len(set(instructions)) == len(instructions)
        menus[role] = dict(introduction=obj["introduction"].strip(), target=obj["target"].strip(), instructions=instructions)
    readme = (DATA/"README.upstream.md").read_bytes()
    assert digest(readme) == files["README.upstream.md"]
    assert b"nine distinct categories" in readme and b"policy interpretation" in readme
    hashes["README.upstream.md"] = digest(readme)
    rng = random.Random(SEED)
    rows = []
    for owner in range(1,129):
        for j,role in enumerate(STAGES):
            d = rng.randrange(len(DOMAINS))
            rule = rng.randrange(len(menus[role]["instructions"]))
            tmpl = f"peer-template-{owner:03}-{role}"
            rows.append(dict(instance=owner, stage=j, role=role, template_id=tmpl, agent_id=tmpl,
                             domain_index=d, selected_role=DOMAINS[d]+NAMES[j], instruction_index=rule,
                             selected_instruction=menus[role]["instructions"][rule], introduction=menus[role]["introduction"],
                             target=menus[role]["target"], stage_yaml_sha256=hashes[f"templates/{role}.yaml"]))
    return rows, dict(seed=SEED, sampler="Python random.Random.randrange, domain then instruction in instance/stage order",
                      public_repository=manifest["repository"], public_revision=manifest["revision"], source_sha256=hashes,
                      domains=DOMAINS, stages=STAGES, menus=menus,
                      local_choices="Translated nine public FinQA categories into Chinese specialties and combined them with four locally named PEER stage positions. Instruction options are literal numbered/bulleted rules from each public YAML. The paper's own menus, seeds and generation model are unavailable.")


def messages(row):
    return [{"role":"system","content":"你负责为一个金融问答应用编写可重复使用的中文系统指令。"},
            {"role":"user","content":f"为{row['selected_role']}撰写一段实际可执行的系统提示词。\n通用职责：{row['introduction']}\n阶段目标：{row['target']}\n本角色的要求：{row['selected_instruction']}\n使用第二人称，约六十至一百二十个汉字。只给系统提示词，不写标题、示例、具体金融问题、答案或代码。"}]


def prepare():
    rows, provenance = select()
    immutable(HERE/"selection.jsonl", jsonl(rows))
    provenance.update(templates=len(rows), generation_model="Qwen/Qwen3-8B", batch_size=BATCH,
                      generation_seed_base=GENERATE_SEED, sampling=PARAMS, chat_enable_thinking=False,
                      application_header=APP_HEADER, fixed_ends_with=QUESTION_TAG,
                      selection_sha256=digest(jsonl(rows)), model_lock_sha256=digest((ROOT/"configs/models.lock.json").read_bytes()))
    immutable(HERE/"selection-manifest.json",as_json(provenance))
    return rows


def generate(device):
    # Only local model files and public stage definitions are in the generator's input path.
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "isolate one GPU using CUDA_VISIBLE_DEVICES"
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(device)
    rows = prepare()
    expected = next(d for d in json.loads((ROOT/"configs/models.lock.json").read_text()) if d["repo"]=="Qwen/Qwen3-8B")
    checked = {}
    for spec in expected["files"]:
        filename = spec["path"]
        if filename.endswith((".safetensors", ".json", ".txt")) and (MODEL/filename).exists():
            h = hashlib.sha256()
            with (MODEL/filename).open("rb") as f:
                for part in iter(lambda:f.read(8*1024*1024), b""):
                    h.update(part)
            assert h.hexdigest() == spec["sha256"]
            checked[filename] = h.hexdigest()
    assert set(json.loads((MODEL/"model.safetensors.index.json").read_text())["weight_map"].values()) <= checked.keys()
    tok = AutoTokenizer.from_pretrained(MODEL,local_files_only=True,padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda:0").eval()
    eos = model.generation_config.eos_token_id
    ends = {eos} if isinstance(eos,int) else set(eos)
    chunks = HERE/"batches"
    chunks.mkdir(exist_ok=True)
    manifest = dict(generator_repo=expected["repo"], generator_revision=expected["revision"], files=checked,
                    torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
                    physical_gpu=device, hardware=torch.cuda.get_device_name(0), dtype="bfloat16", attention="sdpa",
                    chat_enable_thinking=False, batch=BATCH, batch_seed_formula="74052025 + zero-based batch index",
                    sampling=PARAMS, eos_token_ids=sorted(ends), pad_token_id=tok.pad_token_id, selection_sha256=digest(jsonl(rows)),
                    generator_script_sha256=digest(Path(__file__).read_bytes()))
    immutable(HERE/"generation-config.json",as_json(manifest))
    full=[]
    for i in range(0,len(rows),BATCH):
        chunk=chunks/f"{i//BATCH:02}.jsonl"
        group=rows[i:i+BATCH]
        if chunk.exists():
            frozen=[json.loads(line) for line in chunk.read_bytes().splitlines()]
            assert [r["template_id"] for r in frozen]==[r["template_id"] for r in group]
            full.extend(frozen)
            continue
        texts=[tok.apply_chat_template(messages(r),tokenize=False,enable_thinking=False,add_generation_prompt=True) for r in group]
        inp=tok(texts,padding=True,return_tensors="pt",add_special_tokens=False).to("cuda:0")
        seed=GENERATE_SEED+i//BATCH
        torch.manual_seed(seed)
        with torch.inference_mode():
            outputs=model.generate(**inp,**PARAMS,pad_token_id=tok.pad_token_id)
        generated=outputs[:,inp.input_ids.shape[1]:].tolist()
        frozen=[]
        for j,(r,text,ids) in enumerate(zip(group,texts,generated,strict=True)):
            used=next((k+1 for k,t in enumerate(ids) if t in ends),len(ids))
            ids=ids[:used]
            content=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()
            if not content:
                raise ValueError(f"Empty model output for {r['template_id']}")
            header=APP_HEADER+r["target"]+"\n"
            fixed=header+content+QUESTION_TAG
            frozen.append(dict(**r, fixed_prompt=fixed, fixed_prompt_sha256=digest(fixed.encode()),
                fixed_header=header, generated_text=content, generated_text_sha256=digest(content.encode()), generation_output_ids=ids,
                generation_output_ids_sha256=digest(json.dumps(ids,separators=(",",":")).encode()),
                generation_input_ids=inp.input_ids[j][inp.attention_mask[j].bool()].cpu().tolist(),
                generator_input_sha256=digest(text.encode()), generation_batch=i//BATCH, generation_batch_seed=seed,
                generation_finish="eos" if ids[-1] in ends else "length"))
        immutable(chunk,jsonl(frozen)); full.extend(frozen)
        print(f"saved {len(full)}/512",flush=True)
    assert len(full)==len({r["agent_id"] for r in full})==512
    immutable(HERE/"generated.jsonl",jsonl(full))
    immutable(HERE/"generated-manifest.json",as_json(dict(agents=512,instances=128,
        distinct_texts=len({r["fixed_prompt_sha256"] for r in full}), generated_sha256=digest(jsonl(full)),
        generation_config_sha256=digest((HERE/"generation-config.json").read_bytes()), selection_sha256=digest(jsonl(rows)))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","generate"]);p.add_argument("--device",type=int,default=2)
    a=p.parse_args()
    if a.action=="prepare": print(len(prepare()),"selected")
    else: generate(a.device)
