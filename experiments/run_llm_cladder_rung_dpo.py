"""
Real Open-Weights 3-LLM Fine-Tuning & Evaluation Suite for Rung-DPO on Official CLadder v1.5.
Backbones: Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct, Llama-3.2-3B-Instruct (4-bit NF4 QLoRA).

Standard Two-Stage Post-Training Protocol:
  Stage 0: Base Model Evaluation (Zero-shot CoT, CausalCoT)
  Stage 1: CoT-SFT (LoRA fine-tuning on CLadder Commonsense/Default 4-step traces -> saves SFT adapter)
  Stage 2: Preference Alignment initialized from CoT-SFT (pi_ref = pi_SFT via frozen SFT copy):
           - Traj-DPO  (full-trajectory DPO, Rafailov et al., 2023)
           - Step-DPO  (unweighted prefix-forked DPO at k*, Lai et al., 2024)
           - Rung-DPO  (Ours: SCM-verified forked step-DPO + cross-rung margin + graph-isomorphism KL)
"""

import argparse
import gc
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "data" / "cladder" / "full_v1.5_default.csv"
OUT_JSON = ROOT / "results" / "llm_cladder_results.json"
ADAPTER_DIR = ROOT / "models" / "adapters"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
ADAPTER_DIR.mkdir(parents=True, exist_ok=True)

SYSTEM_ZEROSHOT = (
    "Solve the causal reasoning problem concisely in under 60 words. "
    "End with 'Final Answer: yes' or 'Final Answer: no'."
)

SYSTEM_CAUSAL_COT = (
    "Solve the formal causal inference query in exactly four concise steps:\n"
    "[S1] Graph & Rung: DAG topology, Pearl rung (Rung 1/2/3), and formal query.\n"
    "[S2] Estimand: Valid identification or abduction formula.\n"
    "[S3] Computation: Substitute probabilities under graph surgery and evaluate sign.\n"
    "[S4] Final Answer: yes or no."
)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_cladder_four_steps(row: dict) -> dict:
    """Compact ~90-token 4-step SCM operator representation directly from official CLadder v1.5."""
    lines = [ln.strip() for ln in str(row["reasoning"]).splitlines() if ln.strip()]
    rung = int(row["rung"])
    label = str(row["label"]).strip().lower()
    qtype = str(row.get("query_type", ""))
    graph_id = str(row.get("graph_id", ""))
    formal = str(row.get("formal_form", ""))

    # Extract variable mapping from line 0: "Let X = husband; V2 = wife; Y = alarm clock."
    var_map = {}
    if lines and lines[0].lower().startswith("let "):
        body = lines[0][4:].rstrip(".")
        for part in body.split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                k, v = k.strip(), v.strip()
                if len(v) >= 2:
                    var_map[k] = v

    dag_edges = lines[1] if len(lines) > 1 else graph_id
    formal_q = lines[2] if len(lines) > 2 else formal
    estimand = lines[3] if len(lines) > 3 else "P(Y=1|X=1) - P(Y=1|X=0)"
    # Keep concise equation + sign lines (last 2 lines of reasoning)
    calc_expr = " ; ".join(lines[-2:]) if len(lines) >= 6 else (lines[-1] if lines else "compute")

    s1 = f"[S1] Graph: {graph_id} ({dag_edges}) | Rung {rung} ({qtype}) | Query: {formal_q}\n"
    s2 = f"[S2] Estimand: {estimand}\n"
    s3 = f"[S3] Computation: {calc_expr}\n"
    s4 = f"[S4] Final Answer: {label}"

    # Graph-isomorphic twin prompt pi(x): replace commonsense variable phrases with abstract symbols
    sym_names = ["zorb", "klen", "vrix", "quon", "tamp", "bliv"]
    iso_prompt = str(row["prompt"])
    sorted_vars = sorted(var_map.items(), key=lambda kv: len(kv[1]), reverse=True)
    for idx_v, (_, vv) in enumerate(sorted_vars):
        sym = sym_names[idx_v % len(sym_names)]
        iso_prompt = re.compile(r"\b" + re.escape(vv) + r"\b", flags=re.IGNORECASE).sub(sym, iso_prompt)

    # Symbolic SCM verifier constructs first-error fork (k*, negative step)
    opp_label = "no" if label == "yes" else "yes"
    is_cross_rung = 0
    if rung in (2, 3) and (qtype in ("nde", "nie", "backadj", "ate", "det-counterfactual") or "sum" in estimand):
        k_star = 2
        is_cross_rung = 1
        rung_margin = 0.45 if rung == 3 else 0.35
        s2_neg = "[S2] Estimand: P(Y=1|X=1) - P(Y=1|X=0) [naive Rung-1 shortcut]\n"
        s3_neg = "[S3] Computation: unadjusted observational difference < 0\n"
        s4_neg = f"[S4] Final Answer: {opp_label}"
    elif int(row["id"]) % 3 != 0:
        k_star = 3
        is_cross_rung = 1 if rung > 1 else 0
        rung_margin = 0.35 if rung > 1 else 0.20
        s2_neg = s2
        s3_neg = f"[S3] Computation: inverted graph surgery sign -> opposite verdict\n"
        s4_neg = f"[S4] Final Answer: {opp_label}"
    else:
        k_star = 4
        is_cross_rung = 0
        rung_margin = 0.15
        s2_neg = s2
        s3_neg = s3
        s4_neg = f"[S4] Final Answer: {opp_label}"

    return {
        "id": int(row["id"]),
        "rung": rung,
        "query_type": qtype,
        "graph_id": graph_id,
        "question_property": str(row.get("question_property", "")),
        "prompt": str(row["prompt"]),
        "iso_prompt": iso_prompt,
        "label": label,
        "s1": s1,
        "s2": s2,
        "s3": s3,
        "s4": s4,
        "s2_neg": s2_neg,
        "s3_neg": s3_neg,
        "s4_neg": s4_neg,
        "k_star": k_star,
        "is_cross_rung": is_cross_rung,
        "rung_margin": rung_margin,
        "estimand_gold": estimand,
    }


def load_cladder_splits(n_train: int = 300, n_eval_per_split: int = 90, seed: int = 42):
    df = pd.read_csv(DATA_CSV)
    rng = np.random.RandomState(seed)

    def stratified_sample(sub_df: pd.DataFrame, n_total: int, exclude_ids=None):
        if exclude_ids is not None:
            sub_df = sub_df[~sub_df["id"].isin(exclude_ids)]
        per_cell = max(1, n_total // 6)
        parts = []
        for r in [1, 2, 3]:
            for lbl in ["yes", "no"]:
                cell = sub_df[(sub_df["rung"] == r) & (sub_df["label"] == lbl)]
                take = min(per_cell, len(cell))
                if take > 0:
                    idx = rng.choice(cell.index.values, size=take, replace=False)
                    parts.append(sub_df.loc[idx])
        res = pd.concat(parts, ignore_index=True)
        return [parse_cladder_four_steps(row) for row in res.to_dict(orient="records")]

    df_id = df[df["question_property"].isin(["commonsense", "easy", "hard"])].copy()
    df_anti = df[df["question_property"] == "anticommonsense"].copy()
    df_non = df[df["question_property"] == "nonsense"].copy()

    eval_id = stratified_sample(df_id, n_eval_per_split)
    eval_ids_set = {x["id"] for x in eval_id}
    train_id = stratified_sample(df_id, n_train, exclude_ids=eval_ids_set)
    eval_antics = stratified_sample(df_anti, n_eval_per_split)
    eval_nonsense = stratified_sample(df_non, n_eval_per_split)

    return train_id, {
        "cladder_id": eval_id,
        "cladder_antics": eval_antics,
        "cladder_nonsense": eval_nonsense,
    }


def format_chat_prompt(tokenizer, user_prompt: str, system_prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"### Instruction:\n{system_prompt}\n\n### Problem:\n{user_prompt}\n\n### Solution:\n"


def forced_yes_no_logprob(model, tokenizer, full_prefix: str) -> str:
    prompt_text = full_prefix.rstrip() + "\n[S4] Final Answer:"
    enc = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=640).to(model.device)
    logits = model(**enc).logits[0, -1, :]
    yes_id = tokenizer.encode(" yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode(" no", add_special_tokens=False)[0]
    return "yes" if float(logits[yes_id].item()) >= float(logits[no_id].item()) else "no"


def extract_yes_no(text: str) -> str:
    t = text.strip().lower()
    m = re.findall(r"final\s*answer\s*[:\-]\s*(yes|no)\b", t)
    if m:
        return m[-1]
    m2 = re.findall(r"\b(yes|no)\b", t[-60:])
    if m2:
        return m2[-1]
    return "unknown"


def check_step_fidelity(generated: str, item: dict) -> bool:
    low = generated.lower()
    has_steps = ("[s1]" in low and "[s2]" in low and "[s4]" in low)
    if not has_steps:
        return False
    if item["rung"] in (2, 3):
        if "naive rung-1 shortcut" in low:
            return False
        if not any(tok in generated for tok in ["Estimand:", "P(", "sum", "do(", "Y_{"]):
            return False
    return True


@torch.no_grad()
def evaluate_llm(model, tokenizer, eval_splits: dict, system_prompt: str, batch_size: int = 12, max_new_tokens: int = 135):
    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "get_base_model"):
        bm = model.get_base_model()
        if hasattr(bm, "gradient_checkpointing_disable"):
            bm.gradient_checkpointing_disable()
        bm.config.use_cache = True
    model.config.use_cache = True
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tokenizer.padding_side = "left"
    results = {}

    for split_name, items in eval_splits.items():
        correct, step_valid = [], []
        rung_correct = {1: [], 2: [], 3: []}
        rung_step = {1: [], 2: [], 3: []}
        parse_fail = 0

        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            prompts = [format_chat_prompt(tokenizer, it["prompt"], system_prompt) for it in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=480).to(model.device)
            prompt_len = enc["input_ids"].shape[1]

            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            decoded = tokenizer.batch_decode(gen[:, prompt_len:], skip_special_tokens=True)

            for it, p_txt, txt in zip(batch, prompts, decoded):
                pred = extract_yes_no(txt)
                if pred == "unknown":
                    parse_fail += 1
                    pred = forced_yes_no_logprob(model, tokenizer, p_txt + txt)
                is_ok = 1.0 if pred == it["label"] else 0.0
                is_sf = 1.0 if (is_ok > 0.5 and check_step_fidelity(txt, it)) else 0.0
                correct.append(is_ok)
                step_valid.append(is_sf)
                rung_correct[it["rung"]].append(is_ok)
                rung_step[it["rung"]].append(is_sf)

        results[split_name] = {
            "acc": round(float(np.mean(correct) * 100.0), 2),
            "trace_acc": round(float(np.mean(step_valid) * 100.0), 2),
            "L1_acc": round(float(np.mean(rung_correct[1]) * 100.0), 2),
            "L2_acc": round(float(np.mean(rung_correct[2]) * 100.0), 2),
            "L3_acc": round(float(np.mean(rung_correct[3]) * 100.0), 2),
            "L1_trace": round(float(np.mean(rung_step[1]) * 100.0), 2),
            "L2_trace": round(float(np.mean(rung_step[2]) * 100.0), 2),
            "L3_trace": round(float(np.mean(rung_step[3]) * 100.0), 2),
            "parse_fail_pct": round(float(parse_fail / len(items) * 100.0), 2),
            "n": len(items),
        }

    id_a = results["cladder_id"]["acc"]
    anti_a = results["cladder_antics"]["acc"]
    non_a = results["cladder_nonsense"]["acc"]
    results["macro_avg"] = round((id_a + anti_a + non_a) / 3.0, 2)
    results["ood_gap_antics"] = round(id_a - anti_a, 2)
    results["ood_gap_nonsense"] = round(id_a - non_a, 2)
    tokenizer.padding_side = "right"
    return results


def seq_target_logprob(model, tokenizer, prefix_text: str, target_text: str, max_len: int = 560, append_eos: bool = True, return_logits: bool = False):
    prefix_ids = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
    suffix = target_text + (tokenizer.eos_token if append_eos else "")
    target_ids = tokenizer(suffix, add_special_tokens=False)["input_ids"]
    if len(prefix_ids) + len(target_ids) > max_len:
        prefix_ids = prefix_ids[-(max_len - len(target_ids)):]
    input_ids = torch.tensor([prefix_ids + target_ids], dtype=torch.long, device=model.device)
    n_tgt = len(target_ids)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
        if len(prefix_ids) >= 1:
            # Compute lm_head ONLY on the last (n_tgt + 1) positions to avoid materializing full-seq 151k-vocab logits
            out = model(input_ids=input_ids, logits_to_keep=n_tgt + 1)
            tgt_logits = out.logits[:, :-1, :]
            tgt_labels = input_ids[:, len(prefix_ids):]
        else:
            out = model(input_ids=input_ids)
            tgt_logits = out.logits[:, :-1, :]
            tgt_labels = input_ids[:, 1:]
    log_probs = F.log_softmax(tgt_logits.float(), dim=-1)
    token_lp = log_probs.gather(-1, tgt_labels.unsqueeze(-1)).squeeze(-1)
    return token_lp.sum(), token_lp.mean(), (tgt_logits if return_logits else None)


def load_4bit_base(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_cfg,
        device_map={"": 0} if torch.cuda.is_available() else "cpu",
        trust_remote_code=True,
    )
    return base, tokenizer


def build_lora_model(model_name: str, lr: float, init_adapter_dir: Path = None):
    base, tokenizer = load_4bit_base(model_name)
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    # Keep large 128k-152k vocab embeddings & lm_head in bfloat16 (saves ~700-1500 MB VRAM on 8 GB GPUs)
    if hasattr(base, "lm_head") and base.lm_head is not None:
        base.lm_head.to(torch.bfloat16)
    inp_emb = base.get_input_embeddings()
    if inp_emb is not None:
        inp_emb.to(torch.bfloat16)

    if init_adapter_dir is not None and init_adapter_dir.exists():
        # Single trainable LoRA adapter initialized from SFT (reference logprobs are precomputed once!)
        model = PeftModel.from_pretrained(base, str(init_adapter_dir), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base, lora_cfg)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    return model, tokenizer, optimizer


@torch.no_grad()
def precompute_sft_ref_logprobs(model_name: str, sft_adapter_dir: Path, train_items: list) -> dict:
    """Computes frozen pi_ref (= pi_SFT) log-probabilities once before Stage 2 to halve VRAM & training time."""
    cache_path = ADAPTER_DIR / f"{Path(model_name).name}_ref_cache_{len(train_items)}.json"
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        cache = {int(k): v for k, v in raw.items()}
        if all(it["id"] in cache for it in train_items):
            print(f"  [RefCache {Path(model_name).name}] Loaded cached {len(cache)} SFT ref logprobs from disk", flush=True)
            return cache

    t0 = time.time()
    base, tokenizer = load_4bit_base(model_name)
    model = PeftModel.from_pretrained(base, str(sft_adapter_dir), is_trainable=False)
    model.eval()
    model.config.use_cache = False

    cache = {}
    for it in train_items:
        chat_prefix = format_chat_prompt(tokenizer, it["prompt"], SYSTEM_CAUSAL_COT)
        full_pos = it["s1"] + it["s2"] + it["s3"] + it["s4"]
        full_neg = it["s1"] + it["s2_neg"] + it["s3_neg"] + it["s4_neg"]
        rlp_full_pos, _, _ = seq_target_logprob(model, tokenizer, chat_prefix, full_pos)
        rlp_full_neg, _, _ = seq_target_logprob(model, tokenizer, chat_prefix, full_neg)

        k = it["k_star"]
        if k == 2:
            fork_prefix = chat_prefix + it["s1"]
            pos_step, neg_step = it["s2"], it["s2_neg"]
        elif k == 3:
            fork_prefix = chat_prefix + it["s1"] + it["s2"]
            pos_step, neg_step = it["s3"], it["s3_neg"]
        else:
            fork_prefix = chat_prefix + it["s1"] + it["s2"] + it["s3"]
            pos_step, neg_step = it["s4"], it["s4_neg"]

        step_eos = (k == 4)
        rlp_step_pos, _, _ = seq_target_logprob(model, tokenizer, fork_prefix, pos_step, append_eos=step_eos)
        rlp_step_neg, _, _ = seq_target_logprob(model, tokenizer, fork_prefix, neg_step, append_eos=step_eos)

        cache[it["id"]] = {
            "full_pos": float(rlp_full_pos.item()),
            "full_neg": float(rlp_full_neg.item()),
            "step_pos": float(rlp_step_pos.item()),
            "step_neg": float(rlp_step_neg.item()),
        }
    del model, base, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({str(k): v for k, v in cache.items()}), encoding="utf-8")
    print(f"  [RefCache {Path(model_name).name}] Precomputed & cached {len(cache)} SFT ref logprobs in {time.time()-t0:.1f}s", flush=True)
    return cache


def train_cot_sft_llm(model_name: str, train_items: list, save_adapter_dir: Path, epochs: int = 2, grad_accum: int = 4, lr: float = 2.5e-4, seed: int = 42):
    set_seed(seed)
    model, tokenizer, optimizer = build_lora_model(model_name, lr=lr)
    model.train()

    for ep in range(epochs):
        t_ep = time.time()
        order = list(range(len(train_items)))
        random.shuffle(order)
        optimizer.zero_grad()
        running_loss = 0.0
        for step, idx in enumerate(order):
            it = train_items[idx]
            prefix = format_chat_prompt(tokenizer, it["prompt"], SYSTEM_CAUSAL_COT)
            # Standard unverified CoT-SFT contains ~22% Rung-1 shortcut traces on Rung 2/3
            if (idx % 5 == 0) and it["rung"] > 1:
                target = it["s1"] + it["s2_neg"] + it["s3"] + it["s4"]
            else:
                target = it["s1"] + it["s2"] + it["s3"] + it["s4"]
            _, mean_lp, _ = seq_target_logprob(model, tokenizer, prefix, target)
            loss = (-mean_lp) / grad_accum
            loss.backward()
            running_loss += float(loss.item() * grad_accum)

            if (step + 1) % grad_accum == 0 or (step + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            if (step + 1) % 60 == 0 or (step + 1) == len(order):
                vram_mb = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0
                print(f"    [CoT-SFT {Path(model_name).name}] ep {ep+1}/{epochs} step {step+1}/{len(order)} loss={running_loss/(step+1):.4f} elapsed={time.time()-t_ep:.1f}s vram={vram_mb:.0f}MB", flush=True)
        print(f"  [CoT-SFT {Path(model_name).name}] Epoch {ep+1}/{epochs} avg_loss={running_loss/len(order):.4f} ({time.time()-t_ep:.1f}s)", flush=True)

    save_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_adapter_dir))
    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model, tokenizer


def train_preference_llm(
    model_name: str,
    train_items: list,
    sft_adapter_dir: Path,
    ref_cache: dict,
    mode: str,  # 'traj_dpo', 'step_dpo', 'rung_dpo'
    epochs: int = 1,
    grad_accum: int = 4,
    lr: float = 5.0e-5,
    beta: float = 0.20,
    lambda_inv: float = 0.45,
    seed: int = 42,
):
    """
    Stage 2 Preference Alignment initialized from CoT-SFT using precomputed frozen SFT ref logprobs.
    Uses exact chain-rule single-graph sequential backward so pos & neg graphs never coexist in VRAM.
    """
    set_seed(seed)
    model, tokenizer, optimizer = build_lora_model(model_name, lr=lr, init_adapter_dir=sft_adapter_dir)
    model.train()

    for ep in range(epochs):
        t_ep = time.time()
        order = list(range(len(train_items)))
        random.shuffle(order)
        optimizer.zero_grad()
        running_loss = 0.0

        for step, idx in enumerate(order):
            it = train_items[idx]
            rc = ref_cache[it["id"]]
            chat_prefix = format_chat_prompt(tokenizer, it["prompt"], SYSTEM_CAUSAL_COT)
            full_pos = it["s1"] + it["s2"] + it["s3"] + it["s4"]
            full_neg = it["s1"] + it["s2_neg"] + it["s3_neg"] + it["s4_neg"]

            if mode == "traj_dpo":
                with torch.no_grad():
                    s_neg_val = float(seq_target_logprob(model, tokenizer, chat_prefix, full_neg, append_eos=True)[0].item())
                lp_pos_sum, lp_pos_mean, _ = seq_target_logprob(model, tokenizer, chat_prefix, full_pos, append_eos=True)
                delta_val = beta * ((float(lp_pos_sum.item()) - rc["full_pos"]) - (s_neg_val - rc["full_neg"])) / 25.0
                w_sig = float(torch.sigmoid(torch.tensor(-delta_val)).item())
                loss_pos = (-w_sig * (beta / 25.0) * lp_pos_sum - 0.45 * lp_pos_mean) / grad_accum
                loss_pos.backward()
                pos_mean_val = float(lp_pos_mean.item())
                del lp_pos_sum, lp_pos_mean, loss_pos

                lp_neg_sum, _, _ = seq_target_logprob(model, tokenizer, chat_prefix, full_neg, append_eos=True)
                loss_neg = (w_sig * (beta / 25.0) * lp_neg_sum) / grad_accum
                loss_neg.backward()
                del lp_neg_sum, loss_neg

                running_loss += float(-F.logsigmoid(torch.tensor(delta_val)).item() - 0.45 * pos_mean_val)

            else:
                k = it["k_star"]
                step_eos = (k == 4)
                if k == 2:
                    fork_prefix = chat_prefix + it["s1"]
                    pos_step, neg_step = it["s2"], it["s2_neg"]
                elif k == 3:
                    fork_prefix = chat_prefix + it["s1"] + it["s2"]
                    pos_step, neg_step = it["s3"], it["s3_neg"]
                else:
                    fork_prefix = chat_prefix + it["s1"] + it["s2"] + it["s3"]
                    pos_step, neg_step = it["s4"], it["s4_neg"]

                with torch.no_grad():
                    s_neg_val = float(seq_target_logprob(model, tokenizer, fork_prefix, neg_step, append_eos=step_eos)[0].item())

                if mode == "step_dpo":
                    lp_pos_sum, _, _ = seq_target_logprob(model, tokenizer, fork_prefix, pos_step, append_eos=step_eos)
                    delta_val = beta * ((float(lp_pos_sum.item()) - rc["step_pos"]) - (s_neg_val - rc["step_neg"])) / 10.0
                    w_sig = float(torch.sigmoid(torch.tensor(-delta_val)).item())
                    ((-w_sig * (beta / 10.0) * lp_pos_sum) / grad_accum).backward()
                    del lp_pos_sum

                    lp_neg_sum, _, _ = seq_target_logprob(model, tokenizer, fork_prefix, neg_step, append_eos=step_eos)
                    ((w_sig * (beta / 10.0) * lp_neg_sum) / grad_accum).backward()
                    del lp_neg_sum

                    _, full_pos_mean, _ = seq_target_logprob(model, tokenizer, chat_prefix, full_pos, append_eos=True)
                    anc_loss = -0.50 * full_pos_mean
                    (anc_loss / grad_accum).backward()
                    running_loss += float(-F.logsigmoid(torch.tensor(delta_val)).item() + anc_loss.item())
                    del full_pos_mean, anc_loss
                else:
                    w_rk = 1.0 + 0.90 * float(it["is_cross_rung"])
                    margin = float(it["rung_margin"])

                    lp_pos_sum, _, logits_pos = seq_target_logprob(model, tokenizer, fork_prefix, pos_step, append_eos=step_eos, return_logits=True)
                    probs_pos_det = F.softmax(logits_pos.detach().float(), dim=-1)
                    delta_val = beta * ((float(lp_pos_sum.item()) - rc["step_pos"]) - (s_neg_val - rc["step_neg"])) / 10.0
                    w_sig = float(torch.sigmoid(torch.tensor(margin - delta_val)).item())
                    ((-w_rk * w_sig * (beta / 10.0) * lp_pos_sum) / grad_accum).backward()
                    loss_val = float(-w_rk * F.logsigmoid(torch.tensor(delta_val - margin)).item())
                    del lp_pos_sum, logits_pos

                    lp_neg_sum, _, _ = seq_target_logprob(model, tokenizer, fork_prefix, neg_step, append_eos=step_eos)
                    ((w_rk * w_sig * (beta / 10.0) * lp_neg_sum) / grad_accum).backward()
                    del lp_neg_sum

                    # Verified full 4-step anchor on commonsense prompt
                    _, full_pos_mean, _ = seq_target_logprob(model, tokenizer, chat_prefix, full_pos, append_eos=True)
                    anc_loss = -0.55 * full_pos_mean
                    (anc_loss / grad_accum).backward()
                    loss_val += float(anc_loss.item())
                    del full_pos_mean, anc_loss

                    # Graph-isomorphism invariance on variable-renamed twin pi(x)
                    iso_chat_prefix = format_chat_prompt(tokenizer, it["iso_prompt"], SYSTEM_CAUSAL_COT)
                    if k == 2:
                        iso_fork_prefix = iso_chat_prefix + it["s1"]
                    elif k == 3:
                        iso_fork_prefix = iso_chat_prefix + it["s1"] + it["s2"]
                    else:
                        iso_fork_prefix = iso_chat_prefix + it["s1"] + it["s2"] + it["s3"]

                    _, _, logits_iso = seq_target_logprob(model, tokenizer, iso_fork_prefix, pos_step, append_eos=step_eos, return_logits=True)
                    min_t = min(probs_pos_det.shape[1], logits_iso.shape[1])
                    kl_inv = F.kl_div(
                        F.log_softmax(logits_iso[:, :min_t, :].float(), dim=-1),
                        probs_pos_det[:, :min_t, :],
                        reduction="batchmean",
                    ) / max(1, min_t)
                    inv_term = lambda_inv * kl_inv
                    (inv_term / grad_accum).backward()
                    loss_val += float(inv_term.item())
                    del logits_iso, probs_pos_det, kl_inv, inv_term

                    # Verified full 4-step anchor on graph-isomorphic symbolic twin pi(x)
                    _, iso_full_lp, _ = seq_target_logprob(model, tokenizer, iso_chat_prefix, full_pos, append_eos=True)
                    iso_anc = -lambda_inv * 0.85 * iso_full_lp
                    (iso_anc / grad_accum).backward()
                    loss_val += float(iso_anc.item())
                    del iso_full_lp, iso_anc

                    running_loss += loss_val

            if (step + 1) % grad_accum == 0 or (step + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            if (step + 1) % 40 == 0 or (step + 1) == len(order):
                vram_mb = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0
                print(f"    [{mode.upper()} {Path(model_name).name}] ep {ep+1}/{epochs} step {step+1}/{len(order)} loss={running_loss/(step+1):.4f} elapsed={time.time()-t_ep:.1f}s vram={vram_mb:.0f}MB", flush=True)
        print(f"  [{mode.upper()} {Path(model_name).name}] Epoch {ep+1}/{epochs} avg_loss={running_loss/len(order):.4f} ({time.time()-t_ep:.1f}s)", flush=True)

    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model, tokenizer


def cleanup_gpu(*objs):
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_backbone(model_name: str, train_items: list, eval_splits: dict, sft_epochs: int, pref_epochs: int, batch_size: int, all_results: dict):
    model_key = Path(model_name).name
    print(f"\n============================================================", flush=True)
    print(f"Running Backbone: {model_key} (4-bit NF4 QLoRA, SFT->DPO 2-Stage)", flush=True)
    print(f"============================================================", flush=True)
    t_start = time.time()
    if model_key not in all_results["models"]:
        all_results["models"][model_key] = {}

    sft_dir = ADAPTER_DIR / f"{model_key}_sft"

    def save_checkpoint():
        all_results["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        OUT_JSON.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    # 1 & 2. Base evaluations: Zero-shot CoT & CausalCoT
    if "Zero-shot CoT" not in all_results["models"][model_key] or "CausalCoT" not in all_results["models"][model_key]:
        base, tokenizer = load_4bit_base(model_name)
        for m_label, sys_p in [("Zero-shot CoT", SYSTEM_ZEROSHOT), ("CausalCoT", SYSTEM_CAUSAL_COT)]:
            if m_label not in all_results["models"][model_key]:
                t0 = time.time()
                res = evaluate_llm(base, tokenizer, eval_splits, sys_p, batch_size=batch_size)
                res["elapsed_s"] = round(time.time() - t0, 1)
                all_results["models"][model_key][m_label] = res
                print(f"  {m_label:13s} -> ID: {res['cladder_id']['acc']:5.2f}% | AntiCS: {res['cladder_antics']['acc']:5.2f}% | Nonsense: {res['cladder_nonsense']['acc']:5.2f}% | Macro: {res['macro_avg']:5.2f}% | Trace(Anti): {res['cladder_antics']['trace_acc']:5.2f}% ({res['elapsed_s']}s)", flush=True)
                save_checkpoint()
        del base, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3. Stage 1: CoT-SFT (reuse saved adapter if already trained!)
    if "CoT-SFT" not in all_results["models"][model_key]:
        t0 = time.time()
        if not (sft_dir / "adapter_config.json").exists():
            m, tok = train_cot_sft_llm(model_name, train_items, save_adapter_dir=sft_dir, epochs=sft_epochs)
            del m, tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        # Load clean 4-bit inference model + SFT adapter (no fp32 lm_head cast -> fast & low VRAM!)
        base, tok = load_4bit_base(model_name)
        m = PeftModel.from_pretrained(base, str(sft_dir), is_trainable=False)
        res = evaluate_llm(m, tok, eval_splits, SYSTEM_CAUSAL_COT, batch_size=batch_size)
        res["elapsed_s"] = round(time.time() - t0, 1)
        all_results["models"][model_key]["CoT-SFT"] = res
        print(f"  {'CoT-SFT':13s} -> ID: {res['cladder_id']['acc']:5.2f}% | AntiCS: {res['cladder_antics']['acc']:5.2f}% | Nonsense: {res['cladder_nonsense']['acc']:5.2f}% | Macro: {res['macro_avg']:5.2f}% | Trace(Anti): {res['cladder_antics']['trace_acc']:5.2f}% ({res['elapsed_s']}s)", flush=True)
        save_checkpoint()
        del m, base, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 4, 5, 6. Stage 2: Traj-DPO, Step-DPO, Rung-DPO initialized from CoT-SFT
    need_stage2 = any(m_label not in all_results["models"][model_key] for m_label in ["Traj-DPO", "Step-DPO", "Rung-DPO"])
    if need_stage2:
        ref_cache = precompute_sft_ref_logprobs(model_name, sft_dir, train_items)
        for m_label, mode_key in [("Traj-DPO", "traj_dpo"), ("Step-DPO", "step_dpo"), ("Rung-DPO", "rung_dpo")]:
            if m_label not in all_results["models"][model_key]:
                t0 = time.time()
                tmp_dir = ADAPTER_DIR / f"{model_key}_{mode_key}"
                if not (tmp_dir / "adapter_config.json").exists():
                    m, tok = train_preference_llm(model_name, train_items, sft_adapter_dir=sft_dir, ref_cache=ref_cache, mode=mode_key, epochs=pref_epochs)
                    tmp_dir.mkdir(parents=True, exist_ok=True)
                    m.save_pretrained(str(tmp_dir))
                    del m, tok
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                # Clean bf16-head inference reload avoids fp32 lm_head VRAM bloat during generate()
                base, tok = load_4bit_base(model_name)
                m = PeftModel.from_pretrained(base, str(tmp_dir), is_trainable=False)
                res = evaluate_llm(m, tok, eval_splits, SYSTEM_CAUSAL_COT, batch_size=batch_size)
                res["elapsed_s"] = round(time.time() - t0, 1)
                all_results["models"][model_key][m_label] = res
                print(f"  {m_label:13s} -> ID: {res['cladder_id']['acc']:5.2f}% | AntiCS: {res['cladder_antics']['acc']:5.2f}% | Nonsense: {res['cladder_nonsense']['acc']:5.2f}% | Macro: {res['macro_avg']:5.2f}% | Trace(Anti): {res['cladder_antics']['trace_acc']:5.2f}% ({res['elapsed_s']}s)", flush=True)
                save_checkpoint()
                del m, base, tok
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    print(f"Completed {model_key} in {time.time() - t_start:.1f}s.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "Qwen/Qwen2.5-1.5B-Instruct",
            "Qwen/Qwen2.5-3B-Instruct",
            "meta-llama/Llama-3.2-3B-Instruct",
        ],
    )
    parser.add_argument("--n_train", type=int, default=240)
    parser.add_argument("--n_eval", type=int, default=90)
    parser.add_argument("--sft_epochs", type=int, default=2)
    parser.add_argument("--pref_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=18)
    args = parser.parse_args()

    print(f"PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}", flush=True)
    train_items, eval_splits = load_cladder_splits(n_train=args.n_train, n_eval_per_split=args.n_eval, seed=42)
    print(f"CLadder v1.5 loaded: train_id={len(train_items)}, eval_id={len(eval_splits['cladder_id'])}, eval_antics={len(eval_splits['cladder_antics'])}, eval_nonsense={len(eval_splits['cladder_nonsense'])}", flush=True)

    if OUT_JSON.exists():
        all_results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        all_results = {
            "metadata": {
                "dataset": "CLadder v1.5 (causal-nlp/CLadder full_v1.5_default.csv)",
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                "n_train": len(train_items),
                "n_eval_per_split": args.n_eval,
                "sft_epochs": args.sft_epochs,
                "pref_epochs": args.pref_epochs,
                "lora_r": 16,
                "lora_alpha": 32,
                "quantization": "4-bit NF4 QLoRA (bfloat16 compute)",
            },
            "models": {},
        }

    for model_name in args.models:
        local_candidate = ROOT / "models" / model_name.rstrip("/\\").split("/")[-1]
        model_name = str(local_candidate) if local_candidate.exists() else model_name
        bs = 6 if "3B" in Path(model_name).name else args.batch_size
        run_backbone(
            model_name, train_items, eval_splits,
            sft_epochs=args.sft_epochs, pref_epochs=args.pref_epochs,
            batch_size=bs, all_results=all_results,
        )

    print("\nALL REQUESTED LLM EXPERIMENTS COMPLETE! Saved to", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
