"""Count distinct non-prompt token contexts in the original KVFlow's measured output."""
import hashlib
import json
import struct
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[3]
arm = here / "runs/kvflow"
raw = (arm / "requests.jsonl").read_bytes()
summary = json.loads((arm / "summary.json").read_text())
config = json.loads((root / "models/Meta-Llama-3.1-8B/config.json").read_text())
prompt_contexts = set()
decode_contexts = set()
for line in raw.splitlines():
    row = json.loads(line)
    digest = hashlib.sha256()
    for token in row["input_ids"]:
        digest.update(struct.pack("<I", token))
        prompt_contexts.add(digest.digest())
    for token in row["output_ids"][:-1]:
        digest.update(struct.pack("<I", token))
        decode_contexts.add(digest.digest())
h = config["hidden_size"]
kv = config["num_key_value_heads"] * (h // config["num_attention_heads"])
ff = config["intermediate_size"]
shapes = [(h,h), (h,kv), (h,kv), (h,h), (h,ff), (h,ff), (ff,h)]
per_position = config["num_hidden_layers"] * sum((2 * inputs - 1) * outputs for inputs,outputs in shapes)
count = len(decode_contexts - prompt_contexts)
# NVIDIA Ada architecture whitepaper, appendix A: dense BF16/FP32 tensor work.
rated_tflops, reference_mhz, driver_max_mhz = 165.2, 2520, 3105
optimistic_tflops = rated_tflops * driver_max_mhz / reference_mhz
seconds = per_position * count / (optimistic_tflops * 1e12)
result = dict(kvflow_requests_sha256=hashlib.sha256(raw).hexdigest(),input_prompt_prefixes=len(prompt_contexts),
              distinct_decode_contexts=len(decode_contexts),distinct_decode_contexts_outside_prompts=count,
              dense_ops_per_token=per_position,gemm_shapes_per_layer=shapes,layers=config["num_hidden_layers"],
              required_trillion_ops=per_position * count / 1e12,rated_bf16_fp32_dense_tflops=rated_tflops,
              reference_boost_mhz=reference_mhz,reported_max_sm_mhz=driver_max_mhz,
              optimistic_peak_tflops=optimistic_tflops,conditional_minimum_dense_s=seconds,
              measured_original_s=summary["group_makespan_s"],time_for_10x_s=summary["group_makespan_s"]/10,
              conditional_max_speedup=summary["group_makespan_s"]/seconds)
(here/"dense-work.json").write_text(json.dumps(result, indent=2)+"\n")
