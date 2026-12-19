# Reproducibility Guide (`corridor_extended/`)

## 1. Environment & Hardware

All experiments run on CPU without interfering with GPU services:
- **CPU**: 12-core x86_64 Linux (`nproc = 12`, parallel workers = 10)
- **Python**: `3.12.3`
- **NumPy**: `2.3.2`
- **Matplotlib**: `3.10.5`
- Exact snapshot saved to `results/environment.json`.

## 2. Deterministic Seed Separation

Data-generation seeds and model-initialization seeds are strictly separated across all experiments:
- **Exp 1 (`eval_corridor_extended.py`)**: Protocol B data seeds `10000 + s` ($s \in [0, 29]$), strictly paired across $L \in \{1,2,3,4,6,8\}$; Cloned HMM init seeds `500000 + s*10000 + L*100 + n_train + r*1009`. Protocol A seeds `2025 + s*97`.
- **Exp 2 (`eval_clone_ablation.py`)**: Clone ablation data seeds `20000 + s` ($s \in [0, 19]$), init seeds `700000 + s*10000 + L*500 + c*17 + n_train + r*1009`. Branch ablation data seeds `30000 + B*1000 + s`.
- **Exp 3 (`eval_em_restarts.py`)**: Data seeds `40000 + s` ($s \in [0, 29]$) with disjoint `val` split ($N_{\text{val}}=200$); init seeds `1200000 + s*20000 + L*2000 + mode_idx*200 + n_train + r*1009`; equal-budget init seeds `1900000 + s*10000 + b_idx*500 + n_train + r*1009`.
- **Exp 4 (`eval_mixed_corridors.py`)**: Data seeds `60000 + s*131 + hash((setting, topology)) % 9973` ($s \in [0, 19]$).
- **Theory Verification (`verify_corridor_theory.py`)**: Prop 1 seeds `71000 + s`, Prop 3 seeds `72000 + s`, Prop 4 seeds `75000 + s`.
- **Exp 6 (`eval_first_hitting.py`)**: First-hitting seeds `81000 + s`, synthetic replay seeds `88000 + L*1000 + s`.
- **Paired Bootstrap 95% CIs**: `n_boot = 3000`, `seed = 2025`, resampled strictly over independent **data seeds** (never treating multiple EM restarts on the same dataset as independent samples).

## 3. One-Command Reproduction

```bash
cd /root/autodl-tmp/kv-hmm-upload/experiments/active-hmm/audit-remediation/corridor_extended
bash run_all.sh --resume --workers 10
```

Run a single stage (e.g., unit tests, Exp 3, or figures):

```bash
bash run_all.sh --only test
bash run_all.sh --only exp3 --resume
bash run_all.sh --only plot
```

## 4. Original Artifacts Preserved

The original script (`../eval_corridor_stress.py`), report (`../corridor_stress_test.md`), and JSON (`../corridor_stress_test.json`) are untouched and bit-for-bit reproducible.
