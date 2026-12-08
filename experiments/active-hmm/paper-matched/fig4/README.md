# Fig. 4 single-workflow replay

The runner reads the existing gzipped workloads in `datasets/synthetic/fig4-*.jsonl.gz`. Their SHA-256 values come from the local dataset manifest. Every measured request concatenates the recorded selected agent's fixed token IDs and that step's recorded suffix. Each profile contains one workflow with ten invocations of ten sequential stages. The result records the hash of every prompt as little-endian uint32 token IDs, the entire generated token sequence, the finish reason and the cached token count. [Integrity verification for all eight files](input-verification.json)

Section 4.1 measures elapsed time for each full 10-stage invocation after warming the fixed prompts, then repeats the ten-invocation series ten times. Figure 4 plots average speedup over GPU-only SGLang for Qwen2.5-32B on H100. Our timer includes serial HTTP requests, including the graph arm's `/v1/update` for the current stage. Two untimed fixed-prompt calls per agent prime each freshly started process. Greedy decoding produces exactly the specified 32 or 256 output tokens per stage. Round 1 is the first invocation **after** fixed-prefix warmup. [KVFlow, §4.1](https://proceedings.neurips.cc/paper_files/paper/2025/file/b7971d31a7d5eb0f1eed2f8f6f368195-Paper-Conference.pdf)

The local files are fixed-seed reconstructions of the published shapes. The authors did not provide their sampled token traces. The measured local 8B runs use Llama-3.1-8B BF16 on an RTX 4090 and the reproduction's GPU and host KV budgets. The three local GPUs can run separate benchmark processes concurrently and share host resources. Hardware, model and the number of independent repetitions are properties of each experiment. Ten round latencies within one process provide one series, not ten independent measurements of the whole protocol. GPU-only SGLang is the denominator for the paper-style ratio. The report also computes graph-KVFlow-relative speed and separately records generated-token parity for every pairing. [Dataset provenance](../../../../datasets/README.md)

The graph arm uses the checked-out pristine KVFlow backend, the current agent and the declared stage choices. The HMM arm uses the frozen confirmed policy, the currently submitted agent and an invocation ID. It receives no graph updates. Separate two-clone models for branches=1 and branches=2 were fitted before replay. Training uses the local generator with independent seeds 380000 through 380031 and excludes test prompts, test branch choices and test suffixes. Measured choices come from the immutable test files with seed 2025. [Training source](train.py) and [observations](training)

## What the branch traces can establish

The online filter and a one-clone first-order Markov model were scored on the same eight test files. Both used the same 320 independent training trajectories per branch count. On each file the filter resets for every workflow and forecasts each successor before seeing its identity. On all four single-branch files both models recovered all 90 successor roles. On the four two-branch files, ordered by fixed/dynamic lengths 4096/32, 4096/256, 8192/32 and 8192/256, HMM top-1 was 42, 47, 40 and 45 out of 90. The first-order baseline scored 44, 49, 42 and 44. The HMM's mean negative log likelihood was higher on all four. Each stage in this generator has distinct role IDs, and its next branch is a fresh random draw. These serving results therefore test graph-free cache management. Evidence for learning history-dependent branches comes from a separate workflow where the same role recurs on different paths. [Per-file scores](role-scores.json) · [Scoring code](score_roles.py) · [History-dependent workflow](../../shared-executor/prediction-evaluation.json)

Both cache policies reported 409,600 cached tokens over each 4096/32 series, and 819,200 over each 8192/32 series. The original graph client spent 0.32–0.34 seconds issuing 100 graph updates. For 8192/32 the average generation call totals were 68.935 seconds for KVFlow and 69.127 seconds for HMM. Including graph calls gives 69.276 and 69.128 seconds respectively. This underlines how small the difference is in that configuration. [Client timing, cache counts and per-series results](summary-8b/report.json) · [Timing plot](summary-8b/comparison.png)

## Prefetch and retention on the same 8192/32 single-branch file

| Serving policy | Time for 100 calls, seconds | Relative to HiCache | Independent series |
| --- | ---: | ---: | ---: |
| HiCache | 75.867 | 1.000× | 1 |
| KVFlow retention, prefetch disabled | 76.288 | 0.994× | 1 |
| KVFlow retention and prefetch | 69.276 | 1.095× | 2 |
| HMM retention, prefetch disabled | 76.555 | 0.991× | 1 |
| HMM retention and prefetch | 69.128 | 1.097× | 2 |

All pairings reproduced all 3,200 output tokens. Both policies measured a shorter average runtime with prefetch enabled, by factors of 1.101× for graph KVFlow and 1.107× for HMM. The HMM retention-only server processed 100 observations and 100 bounded prefix admissions with zero HMM prefetch submissions. HiCache, GPU-only and the component arms each have one series. The full policies each have two. [Per-round results and counts](summary-8b/latency.md) · [Retention-only HMM service counters](runs-8b/fig4-8192-32-b1/08-hmm-evict/internal-after.json)

## Reproduce or add configurations

From the project root:

```bash
source environment/runtime.sh
python experiments/active-hmm/paper-matched/fig4/train.py
python experiments/active-hmm/paper-matched/fig4/run.py --device 1 \
    --profile fig4-4096-32-b1 fig4-4096-32-b2 --order kvflow hmm gpu \
    --out experiments/active-hmm/paper-matched/fig4/fresh-runs
python experiments/active-hmm/paper-matched/fig4/report.py \
    --runs experiments/active-hmm/paper-matched/fig4/fresh-runs \
    --out experiments/active-hmm/paper-matched/fig4/fresh-summary
```

Give separate GPUs distinct profiles or trial indices. `--start` selects a fresh trial index when adding an independent repetition. `--order` supports GPU-only, HiCache, graph KVFlow and active HMM. For a component ablation, `kvflow-evict` and `hmm-evict` apply the matching full policy with the upstream `--disable-prefetch` switch. Both retain on-demand loads. The graph arm continues issuing graph updates and the HMM arm continues estimating future accesses and managing retention. By default each trial processes all ten rounds. The output contains process arguments, backend commit, model path, cache limits, trace hashes and per-stage output token IDs. The report rechecks all prompt hashes against the source and compares all generated positions and stop reasons. A ratio with differing outputs remains a timing observation. The dedicated Qwen2.5-32B three-stage pipeline protocol uses its own frozen source and settings. [PP3 protocol](../pp3/README.md)
