"""Prepare detached, isolated single-GPU Llama BF16 diagnostic checkouts, or just verify patches."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
SOURCES = {"graph":("kvflow-ab-baseline","1224da8efbd4c75ee84d20815ac171ccb25939d8"),
           "hmm":("kvflow-hmm-confirmed","22ab2619dff97589c10282a71de6da623f4a8785")}
LAYERS = Path("python/sglang/srt/layers")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def transformations(source):
    changes = {}
    for rel,old,new,count in (
        (LAYERS/"quantization/unquant.py", "        return F.linear(x, layer.weight, bias)",
         "        from sglang.srt.layers._peer_tml_ops import matmul_persistent\n"
         "        assert x.is_cuda and x.ndim == 2 and x.dtype == torch.bfloat16\n"
         "        return matmul_persistent(x, layer.weight.T, bias)", 2),
        (LAYERS/"logits_processor.py","                logits = torch.matmul(\n                    hidden_states.to(lm_head.weight.dtype), lm_head.weight.T",
         "                from sglang.srt.layers._peer_tml_ops import matmul_persistent\n"
         "                assert hidden_states.is_cuda and hidden_states.ndim == 2 and lm_head.weight.dtype == torch.bfloat16\n"
         "                logits = matmul_persistent(\n                    hidden_states.to(lm_head.weight.dtype), lm_head.weight.T",1)):
        text = (source/rel).read_text()
        assert text.count(old) == count, rel
        output = text.replace(old,new)
        compile(output,str(rel),"exec")
        changes[rel] = output
    return changes


def git(path,*cmd):
    return subprocess.check_output(["git","-C",str(path),*map(str,cmd)],text=True).strip()


def prepare(write):
    record = {}
    for arm,(source_name,rev) in SOURCES.items():
        source = ROOT/"runtime"/source_name
        assert git(source,"rev-parse","HEAD")==rev and not git(source,"status","--porcelain")
        changes = transformations(source)
        vendor=HERE/"vendor/tml_ops.py"
        assert sha(vendor.read_bytes())=="dec3895a6d8ebdde31a1007f68d8f6fa562f3af2f96fee94c647075078811ddb"
        record[arm] = dict(original=rev,changes={str(p):sha(text.encode()) for p,text in changes.items()})
        if write:
            dest=HERE/"worktrees"/arm
            dest.parent.mkdir(exist_ok=True)
            if dest.exists():
                raise FileExistsError(dest)
            git(source,"worktree","add","--detach",dest,rev)
            for path,text in changes.items():
                (dest/path).write_text(text)
            shutil.copyfile(vendor,dest/LAYERS/"_peer_tml_ops.py")
            shutil.copyfile(HERE/"vendor/LICENSE",dest/LAYERS/"_peer_tml_LICENSE")
            git(dest,"add",LAYERS)
            git(dest,"-c","user.name=KVFlow numerical diagnostic","-c","user.email=local@localhost",
                "commit","-m","Isolate upstream fixed BF16 GEMM for PEER numerical diagnostic")
            record[arm]["staged"] = git(dest,"rev-parse","HEAD")
    assert record["graph"]["changes"]==record["hmm"]["changes"]
    return record


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",action="store_true")
    a=p.parse_args()
    result=prepare(a.stage)
    (HERE/("staged.json" if a.stage else "patch-check.json")).write_text(json.dumps(result,indent=2)+"\n")
