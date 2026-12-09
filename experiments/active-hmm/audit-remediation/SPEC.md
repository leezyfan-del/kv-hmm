# KVFlow-HSMM Audit Remediation & Substantial-Lead Engineering Specification

> Working directory: `/root/autodl-tmp/KVFlow-NeurIPS2025`
> Hardware verified: **2× NVIDIA GeForce RTX 4090 (24 GiB VRAM each: `GPU 0` and `GPU 1`)**

---

## 0. Audit Issues You Must Fix (Non-Negotiable)

Claude audited `c97fc50` / `unified-results.md` and found the following flaws. Every single one MUST be resolved:

1. **Unfair Denominator & Mixed Attribution (Audit §1, §3.1, Rec 1–2)**:
   - Prior headline (`11–14×`) compared `HSMM + Speculative Decode` against `Original KVFlow + Standard Decode`.
   - **Fix**: Report **Same-Decoder KV Cache Speedups (`T(KVFlow, D) / T(HSMM, D)`)** as the **primary conclusion**, measured for:
     - Standard autoregressive decode (`std`): `kvflow-repaired-std` vs `hmm-std`
     - Off-the-shelf Prompt-Lookup speculative decode (`pld`): `kvflow-repaired-pld` vs `hmm-pld`
     - Trained `RoleSpecModel` speculative decode (`rolespec`): `kvflow-repaired-rolespec` vs `hmm-rolespec`
   - Report **Speculative Decoding (`RoleSpecModel` vs `PLD` vs `std`)** strictly as a **separate, orthogonal table**.
   - Log & attribute mechanism counters (`initial_device_hit_tokens`, `host_hit_tokens`, `hicache_wait_ms`, `h2d_prefetch_tokens`, `d2h_write_ops`, `no_free_slots`, `accepted_draft_tokens_per_verify`).

2. **Degenerate Synthetic Loop Workload (Audit §2, Rec 3)**:
   - Uniform random tokens `[256, 32000)` on base `Meta-Llama-3.1-8B` collapsed 100% into short cycles (`period <= 24`, unique token ratio ~`1.3%`).
   - **Fix**: Build SHA-256-locked **natural-language multi-agent workloads** on **`Qwen3-8B` (Instruct, chat template with `enable_thinking=False`)** using real financial questions from `datasets/peer/v20240704/FinQA.jsonl` and coherent financial/quantitative domain handbooks (**ZERO random token IDs**).
   - Quantify and assert **output non-degeneracy** on every suite:
     - `periodic_collapse_rate`: fraction of outputs whose final 75% of tokens repeat with period `<= 24` (**must be `< 0.05`**, target `0.00`).
     - `mean_unique_token_ratio`: mean `len(set(output_ids)) / len(output_ids)` (**must be `> 0.45`**).
     - `corpus_distinct_4`: distinct 4-grams / total 4-grams (**must be `> 0.50`**).

3. **CUDA Graph Disabled, Insufficient Repetitions, & Test-Set Tuning (Audit §3.3–3.5, Rec 4)**:
   - **CUDA Graph MUST BE ON** (`disable_cuda_graph == False`) on **100% of runs**! Assert `server_config["disable_cuda_graph"] is False`.
   - **10 Independent Interleaved Repetitions**: Every primary benchmark MUST run **10 independent repetitions (`rep 1..10`)** on the **exact same physical GPU**, alternating arm order between odd and even repetitions (`A->B->C...` on odd reps, `...C->B->A` on even reps) with fresh server starts per arm-rep, reporting **`mean ± sample_std` (and 95% CI)**.
   - **Strict Train / Val / Test Split & Zero Magic Constants**:
     - Disjoint FinQA split: **Train** (`0..29`), **Validation** (`30..44`), **Held-Out Test** (`45..99`).
     - Fit `AgentDistanceHMM` and `RoleSpecModel` (2-state Baum-Welch EM copy/free HMM + per-role `3/4`-gram continuation tries — replacing hardcoded `REDRAW=0.03, COPY=0.96`!) **strictly on Train**, tune discrete thresholds (`prefetch_threshold`, `clones`, `draft_width W`, `gate_threshold`) **strictly on Validation**, lock with `"test_files_read": false`, and NEVER tune on Test!

4. **Missing Working KVFlow Denominator on Fig 5 / Concurrent Runs (Audit §4.4)**:
   - Keep `runtime/kvflow-ab-baseline` (`1224da8`) untouched.
   - Create `runtime/kvflow-repaired-baseline` from `1224da8` fixing ONLY KVFlow's fatal crash/deadlock bugs so Fig 5 (`64` concurrent workflows) and tight-memory `8192` workloads have a **working, fair `kvflow-repaired` denominator**.

---

## 1. Engine Worktrees & Code Modifications

### 1.1 Create `runtime/kvflow-repaired-baseline` (Branched from `1224da8efbd4`)
```bash
git -C /root/autodl-tmp/KVFlow-NeurIPS2025/source/KVFlow worktree add -b baseline/kvflow-repaired \
  /root/autodl-tmp/KVFlow-NeurIPS2025/runtime/kvflow-repaired-baseline 1224da8efbd4c75ee84d20815ac171ccb25939d8
```
Apply ONLY these minimal crash-safety & fair-baseline patches (preserve KVFlow's exact graph eviction algorithm, `write_through` policy, and `AgentManager` priority formula!):
1. `python/sglang/srt/mem_cache/hiradix_cache.py`:
   - In `evict_host()` (around line 371): after `del x.parent.children[k]`, clear `x` from `self.agent_manager.agent_to_last_nodes`:
     ```python
     x.host_value = None
     if self.agent_manager is not None:
         hints = self.agent_manager.agent_to_last_nodes
         for agent_id, remembered in hints.items():
             if x in remembered:
                 hints[agent_id] = remembered - {x}
     ```
   - In `load_back()` (around line 386): inside `while node != self.root_node:`, verify parent-child attachment (`parent = node.parent; if parent is None or parent.children.get(self.get_child_key_fn(node.key)) is not node: return None`), and around `self.evict(len(host_indices))` (line 439), wrap with `last_hit_node.protect_host()` / `finally: last_hit_node.release_host()`.
2. `python/sglang/srt/mem_cache/radix_cache.py`:
   - In `_print_helper()` (around line 523): fix `AttributeError: 'str' object has no attribute 'hit_cnt'` using `agents_str = "{" + ", ".join(map(str, current_node.agents)) + "}"`.
3. `python/sglang/srt/managers/scheduler_output_processor_mixin.py`:
   - In `DispatchLoadTasks()` (around line 799): bound prefetch `mem_quota` so KVFlow prefetch does not lock 100% of device KV slots needed by active requests:
     ```python
     free = self.tree_cache.token_to_kv_pool_allocator.available_size()
     evictable = self.tree_cache.evictable_size()
     reserve = max(512, (self.server_args.max_running_requests or 16) * 64)
     quota = max(0, free + evictable - reserve)
     dv_indices = self.tree_cache.load_back(n, mem_quota=quota, priority=step+1, check_reserve=True)
     ```
4. `python/sglang/srt/managers/schedule_batch.py`:
   - Add a helper `_drain_hicache_and_evict_if_needed(self, min_tokens: int)`: if `getattr(self.tree_cache, "check_hicache_events", None)` exists, call `self.tree_cache.check_hicache_events()` and `self._evict_tree_cache_if_needed(min_tokens)`. If `self.token_to_kv_pool_allocator.available_size() < min_tokens` while `getattr(self.tree_cache, "ongoing_load_back", None) or getattr(self.tree_cache, "ongoing_write_through", None)`, poll `check_hicache_events()` every `1 ms` (up to `2.0s`) and retry `_evict_tree_cache_if_needed(min_tokens)`!
   - Call `_drain_hicache_and_evict_if_needed(num_tokens)` in `alloc_token_slots()` (before OOM check, line 996) AND in `retract_decode()` (before asserting `available_size() > 0` at line 1472 and before checking `_get_available_size()`).
5. Speculative Decoder Parity Support (`--verified-repeat-tokens`, `--verified-repeat-gate`, `--role-spec-model`, `--hicache-wait-metrics`):
   - Port `hmm_shadow/{__init__.py,lag_draft.py,reference_draft.py,role_spec.py,verified_decode.py}` + the minimal `verified_decode` and `hicache_wait_metrics` hooks into `scheduler.py`, `schedule_batch.py` (`ModelWorkerBatch.skip_cuda_graph`, `Req.verify_dirty_start`), `model_runner.py` (skip CUDA graph when `forward_batch.skip_cuda_graph` or check how `02d2ca5` wired `skip_cuda_graph`), `server_args.py`, and `qwen3` model_type if running Qwen3 on repaired baseline. (Check `git diff 1224da8..02d2ca5 -- python/sglang/srt/model_executor/` for `skip_cuda_graph`!).
6. Commit cleanly on `baseline/kvflow-repaired`.

### 1.2 Create `runtime/kvflow-hsmm-audited` (Branched from `02d2ca5`)
```bash
git -C /root/autodl-tmp/KVFlow-NeurIPS2025/source/KVFlow worktree add -b audit/hsmm-v2 \
  /root/autodl-tmp/KVFlow-NeurIPS2025/runtime/kvflow-hsmm-audited 02d2ca5
```
Apply these upgrades on `runtime/kvflow-hsmm-audited`:
1. **`python/sglang/srt/hmm_shadow/agent_policy.py` (Unconditional Multi-Branch Belady Scores & Distances)**:
   - In `AgentReusePlanner.observe()` (lines 425–458):
     - Remove `if confident or top2_mass >= 0.75:` around `sparse_scores`! Whenever `idx_agent is not None`, **always** compute `vals = post_cl @ self._value_table[cl, cols]` and populate `sparse_scores` for `val >= 0.01`, incorporating the 1-step HSMM/online delta (`val_adj = max(0.0, val + float(next_vec[col] - raw_step1[col]))` where `raw_step1` is `cdf_before_online[0]`).
     - Compute `dist_thresh = min(self.confidence, float((self.model.metadata or {}).get("distance_cdf_threshold", 0.22)))` so `distances` are populated (`reached = cdf >= dist_thresh`) even on 2-branch (`0.50`) and 4-branch (`0.25`) workflows instead of abstaining (`distances = {}`)!
     - Read `prefetch_thresh = float((self.model.metadata or {}).get("prefetch_threshold", min(self.confidence, 0.35)))` for `confident = float(next_vec.max()) >= prefetch_thresh`.
2. **`python/sglang/srt/hmm_shadow/cache_policy.py` (High-Posterior Single-Branch Prefetching)**:
   - In `HMMCachePolicy.observe()` (lines 138–160):
     - Read `alt_thresh = float((self.planner.model.metadata or {}).get("alt_prefetch_threshold", 0.30))`.
     - Only set `req.hmm_alternate_agent = second` if `p_second >= alt_thresh` AND `p_first < 0.75`. When the 4-clone latent posterior identifies the domain track (`p_first >= 0.75`), prefetch ONLY the single predicted specialist!
3. **`python/sglang/srt/mem_cache/memory_pool_host.py`**:
   - In `load_to_device_all_layer()` (line 435): change `block_quota = 1` to `block_quota = 2` for `priority >= 1` (`11.19 GB/s` vs `9.51 GB/s`).
4. **`python/sglang/srt/hmm_shadow/role_spec.py` + `verified_decode.py` + `server_args.py` + `scheduler.py`**:
   - Implement `PromptLookupDraft` (`gate == "pld"`): parameter-free request-local longest-suffix lookup (`k = 4, 3, 2` over `origin_input_ids[-8192:] + output_ids`), proposing up to `count` tokens. Zero HMM, zero magic constants.
   - Implement `RoleSpecModel` / `RoleSpecDraft` (`gate == "rolespec"`, `--role-spec-model <path.json>`):
     - Loads JSON fitted exclusively on Train (`assert data["metadata"]["test_files_read"] is False`):
       - `copy_hmm`: 2-state (`free`, `copy`) `initial`, `transition`, `emit_match` fitted via Baum-Welch EM on Train outputs.
       - `lag_hmm`: `L=8` lag `redraw`, `copy_prob`, `prior` fitted via MLE/EM on Train outputs.
       - `role_ngrams`: per-`agent_id` `4`-gram and `3`-gram continuation sequences + empirical probability + global fallback learned strictly from Train outputs.
       - `gate_threshold`, `min_ngram_prob`, `selected_width`: selected on Validation.
     - During `_propose_req(req, count)`: causally updates `copy_hmm` & `lag_hmm` on verified `req.output_ids`, evaluates within-request suffix match, `role_ngrams[req.agent_id]`, and `lag_hmm`, and returns the highest expected-accept candidate `[:count]`.
   - Wire `--role-spec-model` in `server_args.py`, `scheduler.py`, and `verified_decode.py` (`choices=["hmm", "period", "reference", "adaptive", "pld", "rolespec"]`).
5. **Check `VerifiedDecode` CUDA Graph compatibility**:
   - Inspect `git diff 1224da8..02d2ca5 -- python/sglang/srt/model_executor/model_runner.py python/sglang/srt/model_executor/forward_batch_info.py` in `source/KVFlow` to confirm `skip_cuda_graph` works cleanly when CUDA Graph is ON (`disable_cuda_graph == False`)!
6. Commit cleanly on `audit/hsmm-v2`.

### 1.3 Update `scripts/serve.sh`
Add non-breaking env toggle:
- If `${KVFLOW_ENABLE_CUDA_GRAPH:-0}` == `"1"`, do **NOT** pass `--disable-cuda-graph` in `flags`, and append `--cuda-graph-max-bs "${KVFLOW_CUDA_GRAPH_MAX_BS:-64}"`.
- Otherwise keep `--disable-cuda-graph` so legacy scripts remain unchanged.

---

## 2. Workloads, Training, & Benchmarking (`experiments/active-hmm/audit-remediation/`)

Create directory `/root/autodl-tmp/KVFlow-NeurIPS2025/experiments/active-hmm/audit-remediation/` with:

1. **`metrics.py`**:
   - Compute `periodic_collapse_rate` (exact check: for each output, inspect last `max(4, len - len//4)` tokens; mark collapsed if any period `1 <= p <= 24` repeats cleanly across the tail), `mean_unique_token_ratio`, `corpus_distinct_4`, `mean`, `sample_std` (`stdev`), `ci95`, paired ratios, and token-parity verification.
2. **`build_natural_workloads.py`**:
   - Load `models/Qwen3-8B` tokenizer (`enable_thinking=False`) and `datasets/peer/v20240704/FinQA.jsonl`.
   - Disjoint split: `train` (`0..29`), `val` (`30..44`), `test` (`45..99`). Assert zero question overlap!
   - Build two single-workflow 10-stage latent-domain suites (`nat-qwen3-b4-8192-32` and `nat-qwen3-b4-4096-64`):
     - 25 distinct agents: even stages (`0,2,4,6,8`) have 4 domain specialists (`Valuation`, `Credit`, `Accounting`, `Macro`); odd stages (`1,3,5,7,9`) have 1 shared cross-domain agent each (`SharedNormalizer`, `SharedQuantAuditor`, `SharedRiskGate`, `SharedCompliance`, `SharedSignoff`).
     - Latent domain `d in {0,1,2,3}` persists across stages with `p=0.92` (`0.08` cross-domain handoff).
     - Each agent's fixed system+handbook prefix is coherent, domain-specific natural language (structured analytical frameworks, IFRS/GAAP rules, valuation equations, checklists, formatting rules) tokenized cleanly to **exact length `8192` tokens** (or `4096` tokens) with ZERO random token IDs!
     - Dynamic user prompt contains the real FinQA question + stage directive (`~100-180` tokens). `max_new_tokens = 32` (`8192`) or `64` (`4096`), `temperature = 0`.
   - Build one concurrent multi-persona PEER suite (`nat-peer-qwen3-c32`, `32` concurrent workflows = `128` requests per cohort, `12` domain PEER teams = `48` distinct agents with `1536`-token coherent domain handbooks, `max_new_tokens=48`, `admission=16`, `gpu_slots=24576`, `host_gb=20`, CUDA Graph ON).
3. **`train_and_select.py`**:
   - Collect real `Qwen3-8B` outputs strictly on `train` (`0..29`) and `val` (`30..44`).
   - Fit `AgentDistanceHMM` (`clones in {1, 2, 4}`) and `RoleSpecModel` (`copy_hmm`, `lag_hmm`, `role_ngrams`) **strictly on Train**, select `clones`, `prefetch_threshold`, `draft_width W`, and `gate_threshold` **strictly on Validation**, save locked JSONs with `train_sha256`, `val_sha256`, and `"test_files_read": false`.
4. **`test_audit_components.py`**:
   - CPU unit tests covering:
     - `AgentReusePlanner` non-abstention & demand ranking on 4-branch workflows (`sparse_scores` non-empty, `distances` populated).
     - `RoleSpecModel` EM fitting + `PromptLookupDraft` causality + `test_files_read is False`.
     - `kvflow-repaired-baseline` detached host leaf cleanup + `load_back` + `_print_helper` fix.
     - `metrics.py` periodicity detection (verifies legacy random-token outputs score `~1.0` collapse vs normal English `0.0`!).
5. **`run_benchmarks.py`**:
   - Supports running independent suites in parallel on `GPU 0` and `GPU 1` (`--device 0` and `--device 1`), **never sharing a GPU**, executing **10 independent interleaved repetitions (`rep 1..10`)** per suite (alternating forward/reverse arm order on odd/even reps with fresh server launches), enforcing `assert server_config["disable_cuda_graph"] is False`, checking `git status --porcelain == ""`, verifying `100/100` exact output & `finish_reason` parity on all `B=1` arms, and logging full mechanism telemetry (`hicache_wait_metrics`, `hmm_cache_stats`, `verified_decode_stats`, `cached_tokens`).
   - Benchmark Suites to execute:
     - **`GPU 0`**:
       1. `nat-qwen3-b4-8192-32`: **10 interleaved reps** (`gpu-std`, `kvflow-repaired-std`, `hmm-std`, `kvflow-repaired-pld`, `kvflow-repaired-rolespec`, `hmm-rolespec`, plus 1 check of raw `kvflow-std` `1224da8`). Use `--max-running-requests 32 --cuda-graph-max-bs 32` (or `64` if selected `W > 31`, though select `W in {8, 15, 31}` so `1 + 31 = 32` fits cleanly in CUDA Graph!). Wait: check `gpu_slots = 3 * ctx` vs `24960` (`8192+256+32 = 8480`, `3 * 8480 = 25440`), verify VRAM fits `Qwen3-8B` + CUDA Graph cleanly (`mem_fraction_static 0.94` or `0.90` if needed — check `scripts/serve.sh` first!).
       2. `fig5-llama-1024-c64`: **5–10 interleaved reps** (`gpu-std`, `kvflow-repaired-std`, `hmm-std`, plus raw `kvflow-std` crash/parity check and 40-req `B=1` deterministic parity check) with CUDA Graph ON (`--max-running-requests 16 --cuda-graph-max-bs 16`).
       3. `fig4-8192-32-b2`: **10 interleaved reps** with CUDA Graph ON (`gpu-std`, `kvflow-std`, `hmm-std`, `kvflow-rolespec`, `hmm-rolespec`) so legacy Fig 4 is transparently re-measured with CUDA Graph ON!
     - **`GPU 1`**:
       1. `nat-qwen3-b4-4096-64`: **10 interleaved reps** (`gpu-std`, `kvflow-repaired-std`, `hmm-std`, `kvflow-repaired-pld`, `kvflow-repaired-rolespec`, `hmm-rolespec`), CUDA Graph ON, `100/100` parity.
       2. `nat-peer-qwen3-c32`: **10 interleaved reps** (`gpu-std`, `kvflow-repaired-std`, `hmm-std`), CUDA Graph ON (`--max-running-requests 16 --cuda-graph-max-bs 32`), plus 32-request `B=1` deterministic parity proof.
       3. `fig7-128`: **10 interleaved reps** (`gpu-std`, `kvflow-repaired-std`, `hmm-std`), CUDA Graph ON (`--max-running-requests 128 --cuda-graph-max-bs 128`).
6. **`audit_verify.py` & `generate_report.py`**:
   - Automatically audits all JSON artifacts:
     - Zero runs with `disable_cuda_graph == True`.
     - Zero uncommitted git diffs in evaluated worktrees.
     - Zero train/val/test question overlap (`test_files_read is False`).
     - Non-degeneracy thresholds met on all `Qwen3-8B` natural suites (`periodic_collapse_rate < 0.05`, `mean_unique_token_ratio > 0.45`, `corpus_distinct_4 > 0.50`).
     - `100%` exact token parity on all single-workflow arms (`100/100` per rep).
     - Generates `AUDIT_REMEDIATION_REPORT.md`, `audit-results.json`, and clean CSV tables separating **Table 1 (Pure Same-Decoder Cache Speedup)**, **Table 2 (Same-Decoder Speculative Cache Speedup + Mechanism Telemetry)**, **Table 3 (Orthogonal Speculative Decoding)**, **Table 4 (Concurrent Fig 5 & Fig 7 with Working KVFlow Denominator)**, and **Table 5 (Output Non-Degeneracy Audit)**.
7. Finally, update `/root/autodl-tmp/KVFlow-NeurIPS2025/README.md`, `/root/autodl-tmp/KVFlow-NeurIPS2025/experiments/active-hmm/paper-matched/README.md`, and sync `/root/autodl-tmp/kv-hmm-upload/` documentation so headlines accurately reflect same-decoder cache gains and orthogonal speculative decoding.

---

## 3. Escalation Rule
Do NOT silently compromise on any audit requirement. If CUDA Graph OOMs, or `kvflow-repaired-baseline` fails to run Fig 5, or `periodic_collapse_rate >= 5%`, or single-workflow parity fails, or pure same-decoder cache speedup is weak (`< 1.15×`), report exact logs and metrics immediately back to the parent coordinator (`Carbon`) for review.
