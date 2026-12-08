import json
import re
import statistics
from collections import Counter
from pathlib import Path

folder=Path(__file__).resolve().parent
design=json.loads((folder/"design.json").read_text())
summary={}
for path in sorted(p for p in folder.glob("[0-9][0-9]-*") if p.is_dir()):
    report=path/"oracle-check.json"
    if not report.exists():
        continue
    check=json.loads(report.read_text())
    health=dict(completed=check["completed"],oracle_parity=check["oracle_parity"],
                returncode=check["returncode"],gpu_slots=check.get("observed_gpu_slots"),
                host_slots=check.get("observed_host_slots"),failure=check.get("failure_evidence"))
    log=(path/"server.log").read_text(errors="replace")
    health["observed_HTTP_200_generations_including_warmups"]=len(re.findall(r'"POST /generate HTTP/1.1" 200',log))
    health["observed_HTTP_200_graph_updates"]=len(re.findall(r'"POST /v1/update HTTP/1.1" 200',log))
    if not check["completed"]:
        partial=path/"client/partial-requests.jsonl"
        if partial.exists():
            rows=[json.loads(x) for x in partial.read_text().splitlines()]
            oracle=[json.loads(x) for x in Path(design["oracle"]).read_text().splitlines()]
            keys=("rid","agent","prompt_sha256","output_ids","finish_reason")
            health["completed_client_rows_before_failure"]=len(rows)
            health["oracle_equal_rows_before_failure"]=sum(all(a[k]==b[k] for k in keys) for a,b in zip(rows,oracle))
            health["last_completed_rid"]=rows[-1]["rid"] if rows else None
        health["allocation_evidence"]=[line for line in log.splitlines() if
                                       any(k in line.lower() for k in ("out of memory","available tokens:","allocating ","trying to allocate"))][-4:]
    if check["completed"]:
        rows=[json.loads(x) for x in (path/"client/requests.jsonl").read_text().splitlines()]
        counts=Counter(r["cached_tokens"] for r in rows)
        health.update(cached_tokens=sum(r["cached_tokens"] for r in rows),full_template=sum(r["cached_tokens"]>=4096 for r in rows),
                      cache_token_histogram=dict(sorted(counts.items())),
                      cache_fraction_of_prompt=sum(r["cached_tokens"] for r in rows)/check["statistics"]["prompt_tokens"],
                      oracle_mismatch_count=len(check["differences"]),statistics=check["statistics"])
    summary[path.name]=health
output=dict(exact_template_trie_tokens=design["unique_stable_template_trie_tokens"],arms=summary)
if (folder/"result.json").exists():
    res=json.loads((folder/"result.json").read_text());output["reverse_permitted"]=res["reverse_permitted"]
    if "paired_metrics" in res:
        output["paired_metrics"]=res["paired_metrics"]
(folder/"analysis.json").write_text(json.dumps(output,indent=2)+"\n")
for name,health in summary.items():
    print(name,health["completed"],health["oracle_parity"],health.get("cached_tokens"),health.get("full_template"))
