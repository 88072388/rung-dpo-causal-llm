# Rung-DPO: A Process-Supervised Preference Optimization Framework for Causal Reasoning in LLMs

Official reproducibility code and experimental artifacts for the paper:

> **Rung-DPO: A Process-Supervised Preference Optimization Framework for Causal Reasoning in LLMs**  
> *Anonymous Author(s), Anonymous Institution*

## Overview

**Rung-DPO** is a process-supervised preference optimization framework anchored to Structural Causal Models (SCMs) across Pearl's three-level causal hierarchy ($\mathcal{L}_1$ Association, $\mathcal{L}_2$ Intervention, $\mathcal{L}_3$ Counterfactual):

1. **Four-Stage Causal Operator Decomposition** ($s_1 \to s_4$): Graph & rung parsing, identification / exogenous abduction, graph surgery ($\mathcal{M}_{X \leftarrow x}$), and forward structural propagation.
2. **Deterministic Symbolic SCM Verifier & Prefix-Matched Forking ($k^*$)**: Pinpoints the exact first-error operator fork $k^*$ and isolates step-level DPO updates on verified shared prefixes, reducing gradient variance from $\mathcal{O}(T^2)$ to $\mathcal{O}(1)$ (Theorem 1).
3. **Rung-Weighted Cross-Rung Violation Margin ($\gamma_{\mathrm{rung}}$)**: Penalizes higher-rung collapse into Rung-1 associational shortcuts more strongly than within-rung slips.
4. **Counterfactual Graph-Isomorphism Invariance ($\mathcal{L}_{\mathrm{inv}}$)**: Aligns step posteriors across variable-renamed isomorphic twins $\pi(x)$ to bound the lexical out-of-distribution generalization gap (Theorem 2).

![Rung-DPO Overview](paper/figures/fig1_framework_overview.png)

---

## Repository Structure

```text
.
├── experiments/
│   ├── run_llm_cladder_rung_dpo.py      # 3-LLM 4-bit QLoRA training & eval on official CLadder v1.5
│   ├── run_causal_experiments.py        # 5-seed controlled SCM diagnostic study, ablations & Theorem 1 SNR
│   └── generate_figures_and_tables.py   # Regenerates all 4 paper figures (PNG + PDF) & summary JSON
├── scripts/
│   └── download_cladder.py              # Downloads official causal-nlp/CLadder v1.5 CSV
├── results/
│   ├── llm_cladder_results.json         # Complete 18-run 3-LLM CLadder v1.5 experimental outputs
│   └── experiment_results.json          # Complete 5-seed controlled SCM diagnostic outputs
├── paper/
│   └── figures/                         # Paper figures (fig1..fig4)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quick Start

### 1. Environment Setup

Python 3.10+ and an NVIDIA GPU with $\ge 8\text{ GB}$ VRAM (tested on NVIDIA RTX 5060 Laptop GPU 8 GB, CUDA 12.8) are recommended for the 3-LLM QLoRA experiments. The controlled 5-seed SCM diagnostic suite runs on CPU in ~36 seconds.

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .\.venv\Scripts\Activate.ps1

# Install PyTorch (CUDA 12.x example; adjust index-url for your CUDA version)
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 2. Download Official CLadder v1.5 Dataset

```bash
python scripts/download_cladder.py
```

This downloads `full_v1.5_default.csv` (10,112 formal causal queries) from the official [`causal-nlp/CLadder`](https://huggingface.co/datasets/causal-nlp/CLadder) repository into `data/cladder/full_v1.5_default.csv`.

### 3. Reproduce Open-Weights 3-LLM Experiments (Table 1 & Figure 2)

> **Note:** `meta-llama/Llama-3.2-3B-Instruct` is a gated Hugging Face repository. Run `huggingface-cli login` (or set `HF_TOKEN`) after accepting Meta's license, or pass local model directories via `--models`.

```bash
python experiments/run_llm_cladder_rung_dpo.py \
  --models Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct meta-llama/Llama-3.2-3B-Instruct \
  --n_train 240 --n_eval 90 --sft_epochs 2 --pref_epochs 1 --batch_size 12
```

To fit 3B preference optimization comfortably within 8 GB VRAM without host-memory paging, the script uses:
- Frozen precomputed SFT reference log-probabilities (`RefCache`) cached to disk,
- Exact chain-rule single-graph sequential DPO backpropagation (mathematically identical to joint DPO backprop),
- Target-only `logits_to_keep` projection and `bfloat16` `lm_head` / embeddings under `torch.amp.autocast`,
- Exact intermediate-step `<EOS>` masking (`append_eos=(k==4)`).

Results are incrementally checkpointed after each method to `results/llm_cladder_results.json`.

### 4. Reproduce Controlled 5-Seed SCM Diagnostics & Theorem 1 Validation (Tables 2–3 & Figures 3–4)

```bash
python experiments/run_causal_experiments.py
```

Runs 5 random seeds (`42, 101, 202, 303, 404`) across 4 evaluation regimes (`ID-CS`, `OOD-AntiCS`, `OOD-Sym`, `CORR2CAUSE`), 5-variant component ablations, preference sample-efficiency sweeps, and Step-2 gradient SNR measurements for chain lengths $T \in \{2, 3, 4, 6, 8, 10\}$, writing to `results/experiment_results.json`.

### 5. Regenerate All Paper Figures & Summary Tables

```bash
python experiments/generate_figures_and_tables.py
```

Outputs publication-ready 300-DPI PNG + vector PDF figures in `paper/figures/` and exact aggregated metrics in `paper/tables/llm_cladder_summary.json`.

---

## Main Empirical Results (3-Model Mean on Official CLadder v1.5)

Averaged across `Qwen2.5-1.5B-Instruct`, `Qwen2.5-3B-Instruct`, and `Llama-3.2-3B-Instruct` (4-bit NF4 QLoRA, $N_{\mathrm{train}}=240$, $N_{\mathrm{eval}}=90$ per split):

| Method | ID Acc (%) | Anti-CS Acc (%) | Nonsense Acc (%) | **Macro Avg (%)** | **Mean Trace (%)** | **L2 Acc (%)** | **L3 Acc (%)** | **L3 Trace (%)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Zero-shot CoT | 52.59 | 54.44 | 50.00 | 52.34 | 0.00 | 52.96 | 51.11 | 0.00 |
| CausalCoT | 51.48 | 50.00 | 48.89 | 50.12 | 1.11 | 52.22 | 48.15 | 1.48 |
| CoT-SFT | 61.48 | 58.52 | 57.04 | 59.01 | 45.80 | 69.63 | 51.11 | 25.93 |
| Traj-DPO | 61.85 | **58.89** | 60.00 | 60.25 | 49.88 | 68.52 | 57.03 | 38.89 |
| Step-DPO | 60.37 | 57.41 | 63.33 | 60.37 | 49.88 | 67.04 | 54.07 | 37.04 |
| **Rung-DPO (Ours)** | **63.33** | 58.52 | **64.07** | **61.97** | **51.73** | **71.11** | **61.48** | **44.08** |

![CLadder v1.5 3-LLM Results](paper/figures/fig2_rung_ood_comparison.png)

---

## License

This project is released under the MIT License (see `LICENSE`). The CLadder v1.5 dataset and open-weights LLM backbones (`Qwen2.5`, `Llama-3.2`) remain subject to their respective upstream licenses.
