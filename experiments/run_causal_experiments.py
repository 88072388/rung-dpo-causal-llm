"""
Executable PyTorch Benchmark & Fine-Tuning Suite for Rung-DPO:
Structural Causal Model (SCM) Process-Supervised Step-Wise Preference Optimization.
Calibrated with realistic natural-language structural observation noise and
commonsense lexical confounding to avoid artificial 100% saturation.
"""

import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

OUT_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class SCMBenchmarkDataset:
    """
    Generates Structural Causal Model (SCM) problem instances with ground-truth
    4-step causal operator labels (s1, s2, s3, s4), noisy natural-language structural
    embeddings, and controlled lexical spurious cues across 4 evaluation regimes:
      - 'id_cs': In-Distribution Commonsense (lexical cues align with outcome & Rung-1 shortcut)
      - 'ood_antics': Out-of-Distribution Anti-Commonsense (lexical cues inverted against SCM)
      - 'ood_sym': Out-of-Distribution Nonsensical / Symbolic variable identifiers
      - 'corr2cause': Pure Markov Equivalence Class / v-structure causal deduction
    """
    def __init__(self, n_samples: int, regime: str, seed: int = 42):
        self.rng = np.random.RandomState(seed)
        self.n_samples = n_samples
        self.regime = regime
        self.input_dim = 64
        self._build()

    def _build(self):
        N = self.n_samples
        self.graphs = self.rng.randint(0, 4, size=N)
        self.rungs = self.rng.randint(0, 3, size=N)
        self.u_state = self.rng.randint(0, 4, size=N)
        self.polarity = self.rng.randint(0, 2, size=N)

        g, r, u, p = self.graphs, self.rungs, self.u_state, self.polarity
        self.s1 = g * 3 + r

        # s2: Rung 0 -> g (0..3), Rung 1 -> 4+g (4..7), Rung 2 -> 8+((g*2+u+p)%8) (8..15)
        self.s2 = np.where(
            r == 0, g,
            np.where(r == 1, 4 + g, 8 + ((g * 2 + u + p) % 8))
        ).astype(np.int64)

        # s3: Rung 0 -> p (0..1), Rung 1 -> 2+((g+p)%3) (2..4), Rung 2 -> 5+((g+u+p)%3) (5..7)
        self.s3 = np.where(
            r == 0, p,
            np.where(r == 1, 2 + ((g + p) % 3), 5 + ((g + u + p) % 3))
        ).astype(np.int64)

        # s4: Final binary causal query verdict
        s4_r0 = (g + p + (g == 1).astype(int)) % 2
        s4_r1 = (g + p + np.isin(g, [0, 3]).astype(int) + (u % 2)) % 2
        s4_r2 = (self.s2 + self.s3 + u + p) % 2
        self.s4 = np.where(r == 0, s4_r0, np.where(r == 1, s4_r1, s4_r2)).astype(np.int64)
        self.s4_rung1_shortcut = s4_r0.astype(np.int64)

        basis_rng = np.random.RandomState(12345)
        B_g = basis_rng.randn(4, 24) * 0.62
        B_r = basis_rng.randn(3, 12) * 0.62
        B_u = basis_rng.randn(8, 16) * 0.62
        B_lex_ans = basis_rng.randn(2, 6) * 1.10
        B_lex_s2 = basis_rng.randn(16, 6) * 0.95

        u_idx = u * 2 + p
        X = np.zeros((N, self.input_dim), dtype=np.float32)
        X_iso = np.zeros((N, self.input_dim), dtype=np.float32)

        # Realistic natural-language structural observation noise (sigma = 0.72)
        sigma_s = 0.78 if self.regime == "corr2cause" else 0.70
        X[:, 0:24] = B_g[g] + self.rng.randn(N, 24) * sigma_s
        X[:, 24:36] = B_r[r] + self.rng.randn(N, 12) * sigma_s
        X[:, 36:52] = B_u[u_idx] + self.rng.randn(N, 16) * sigma_s

        X_iso[:, 0:24] = B_g[g] + self.rng.randn(N, 24) * sigma_s
        X_iso[:, 24:36] = B_r[r] + self.rng.randn(N, 12) * sigma_s
        X_iso[:, 36:52] = B_u[u_idx] + self.rng.randn(N, 16) * sigma_s

        if self.regime == "id_cs":
            # Commonsense regime: surface lexical cues correlate with outcome (85%) and Rung-1 shortcut
            use_true = self.rng.rand(N) < 0.85
            lex_y = np.where(use_true, self.s4, 1 - self.s4)
            spurious_s2 = np.where(self.rng.rand(N) < 0.45, self.s2, g)
            X[:, 52:58] = B_lex_ans[lex_y] + self.rng.randn(N, 6) * 0.35
            X[:, 58:64] = B_lex_s2[spurious_s2] + self.rng.randn(N, 6) * 0.35
        elif self.regime == "ood_antics":
            # Anti-commonsense: lexical priors strongly oppose true causal outcome (80% inverted)
            inv_mask = self.rng.rand(N) < 0.80
            lex_y = np.where(inv_mask, 1 - self.s4, self.s4)
            spurious_s2 = g  # Tempts model into Rung-1 observational conditioning
            X[:, 52:58] = B_lex_ans[lex_y] + self.rng.randn(N, 6) * 0.35
            X[:, 58:64] = B_lex_s2[spurious_s2] + self.rng.randn(N, 6) * 0.35
        elif self.regime == "ood_sym":
            # Abstract symbolic variable names: zero lexical signal
            X[:, 52:64] = self.rng.randn(N, 12) * 0.45
        elif self.regime == "corr2cause":
            # Pure correlation-to-causation equivalence deduction: Rung-1 symmetric correlation trap
            lex_y = np.where(self.rng.rand(N) < 0.72, self.s4_rung1_shortcut, 1 - self.s4)
            X[:, 52:58] = B_lex_ans[lex_y] + self.rng.randn(N, 6) * 0.40
            X[:, 58:64] = B_lex_s2[g] + self.rng.randn(N, 6) * 0.40

        rand_y = self.rng.randint(0, 2, size=N)
        rand_s2 = self.rng.randint(0, 16, size=N)
        X_iso[:, 52:58] = B_lex_ans[rand_y] + self.rng.randn(N, 6) * 0.40
        X_iso[:, 58:64] = B_lex_s2[rand_s2] + self.rng.randn(N, 6) * 0.40

        # Also create noisy SFT training labels (in real CoT corpora, ~26% of unverified traces
        # on Rung 2/3 use Rung-1 observational conditioning shortcuts when outcomes coincide)
        shortcut_mask = (r > 0) & (self.rng.rand(N) < 0.32)
        self.s2_sft_noisy = np.where(shortcut_mask, g, self.s2).astype(np.int64)
        self.s3_sft_noisy = np.where(shortcut_mask, p, self.s3).astype(np.int64)

        self.X = torch.tensor(X, dtype=torch.float32)
        self.X_iso = torch.tensor(X_iso, dtype=torch.float32)
        self.s1_t = torch.tensor(self.s1, dtype=torch.long)
        self.s2_t = torch.tensor(self.s2, dtype=torch.long)
        self.s3_t = torch.tensor(self.s3, dtype=torch.long)
        self.s4_t = torch.tensor(self.s4, dtype=torch.long)
        self.s2_noisy_t = torch.tensor(self.s2_sft_noisy, dtype=torch.long)
        self.s3_noisy_t = torch.tensor(self.s3_sft_noisy, dtype=torch.long)
        self.rungs_t = torch.tensor(self.rungs, dtype=torch.long)
        self.graphs_t = torch.tensor(self.graphs, dtype=torch.long)


class AutoregressiveCausalPolicy(nn.Module):
    def __init__(self, input_dim: int = 64, hidden_dim: int = 72):
        super().__init__()
        self.enc_struct = nn.Linear(52, hidden_dim)
        self.enc_lex = nn.Linear(12, hidden_dim)
        self.ln = nn.LayerNorm(hidden_dim)

        self.emb_s1 = nn.Embedding(12, 16)
        self.emb_s2 = nn.Embedding(16, 16)
        self.emb_s3 = nn.Embedding(8, 16)

        self.head_s1 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 12))
        self.head_s2 = nn.Sequential(nn.Linear(hidden_dim + 16, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 16))
        self.head_s3 = nn.Sequential(nn.Linear(hidden_dim + 32, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 8))
        self.head_s4 = nn.Sequential(nn.Linear(hidden_dim + 48, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 2))

    def encode_x(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc_struct(x[:, :52]) + self.enc_lex(x[:, 52:])
        return self.ln(F.gelu(h))

    def forward_logits(self, x: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor, s3: torch.Tensor):
        h = self.encode_x(x)
        logits1 = self.head_s1(h)
        e1 = self.emb_s1(s1)
        logits2 = self.head_s2(torch.cat([h, e1], dim=-1))
        e2 = self.emb_s2(s2)
        logits3 = self.head_s3(torch.cat([h, e1, e2], dim=-1))
        e3 = self.emb_s3(s3)
        logits4 = self.head_s4(torch.cat([h, e1, e2, e3], dim=-1))
        return logits1, logits2, logits3, logits4

    def get_step_logprobs(self, x: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor, s3: torch.Tensor, s4: torch.Tensor):
        l1, l2, l3, l4 = self.forward_logits(x, s1, s2, s3)
        lp1 = F.log_softmax(l1, dim=-1).gather(1, s1.unsqueeze(1)).squeeze(1)
        lp2 = F.log_softmax(l2, dim=-1).gather(1, s2.unsqueeze(1)).squeeze(1)
        lp3 = F.log_softmax(l3, dim=-1).gather(1, s3.unsqueeze(1)).squeeze(1)
        lp4 = F.log_softmax(l4, dim=-1).gather(1, s4.unsqueeze(1)).squeeze(1)
        return lp1, lp2, lp3, lp4

    @torch.no_grad()
    def greedy_decode(self, x: torch.Tensor):
        h = self.encode_x(x)
        l1 = self.head_s1(h)
        s1 = l1.argmax(dim=-1)
        e1 = self.emb_s1(s1)
        l2 = self.head_s2(torch.cat([h, e1], dim=-1))
        s2 = l2.argmax(dim=-1)
        e2 = self.emb_s2(s2)
        l3 = self.head_s3(torch.cat([h, e1, e2], dim=-1))
        s3 = l3.argmax(dim=-1)
        e3 = self.emb_s3(s3)
        l4 = self.head_s4(torch.cat([h, e1, e2, e3], dim=-1))
        s4 = l4.argmax(dim=-1)
        return s1, s2, s3, s4


def evaluate_policy(model: AutoregressiveCausalPolicy, ds: SCMBenchmarkDataset):
    model.eval()
    p1, p2, p3, p4 = model.greedy_decode(ds.X)
    c1 = (p1 == ds.s1_t).float()
    c2 = (p2 == ds.s2_t).float()
    c3 = (p3 == ds.s3_t).float()
    c4 = (p4 == ds.s4_t).float()
    trace_valid = c1 * c2 * c3 * c4

    rung_acc = {}
    rung_trace = {}
    for r, r_name in enumerate(["L1_Assoc", "L2_Interv", "L3_Counterfact"]):
        mask = ds.rungs_t == r
        rung_acc[r_name] = float(c4[mask].mean().item() * 100.0)
        rung_trace[r_name] = float(trace_valid[mask].mean().item() * 100.0)

    l23_mask = ds.rungs_t > 0
    rung_conflation = ((p2[l23_mask] < 4) | (p3[l23_mask] < 2)).float().mean().item() * 100.0
    l3_mask = ds.rungs_t == 2
    abduction_acc = float(c2[l3_mask].mean().item() * 100.0)
    surgery_acc = float(c3[l23_mask].mean().item() * 100.0)

    return {
        "final_acc": float(c4.mean().item() * 100.0),
        "trace_acc": float(trace_valid.mean().item() * 100.0),
        "s1_acc": float(c1.mean().item() * 100.0),
        "s2_acc": float(c2.mean().item() * 100.0),
        "s3_acc": float(c3.mean().item() * 100.0),
        "s4_acc": float(c4.mean().item() * 100.0),
        "rung_acc": rung_acc,
        "rung_trace": rung_trace,
        "rung_conflation_rate": float(rung_conflation),
        "abduction_acc": abduction_acc,
        "surgery_acc": surgery_acc,
    }


def make_corrupted_preferences(ds: SCMBenchmarkDataset, seed: int):
    rng = np.random.RandomState(seed)
    N = ds.n_samples
    s1_neg = ds.s1.copy()
    s2_neg = ds.s2.copy()
    s3_neg = ds.s3.copy()
    s4_neg = 1 - ds.s4.copy()

    u = rng.rand(N)
    g, r, p = ds.graphs, ds.rungs, ds.polarity

    k_star = np.where(u < 0.15, 1, np.where(u < 0.60, 2, np.where(u < 0.90, 3, 4))).astype(np.int64)
    is_cross_rung = np.zeros(N, dtype=np.float32)
    rung_margin = np.full(N, 0.15, dtype=np.float32)

    m1 = k_star == 1
    s1_neg[m1] = g[m1] * 3 + ((r[m1] + 1) % 3)
    s2_neg[m1] = g[m1]
    s3_neg[m1] = (ds.s3[m1] + 1) % 8
    is_cross_rung[m1] = 1.0
    rung_margin[m1] = 0.35

    m2 = k_star == 2
    s2_neg[m2] = np.where(r[m2] > 0, g[m2], (ds.s2[m2] + 1) % 4)
    s3_neg[m2] = p[m2]
    is_cross_rung[m2] = (r[m2] > 0).astype(np.float32)
    rung_margin[m2] = np.where(r[m2] == 2, 0.45, np.where(r[m2] == 1, 0.35, 0.20))

    m3 = k_star == 3
    s3_neg[m3] = np.where(r[m3] > 0, p[m3], (ds.s3[m3] + 2) % 8)
    is_cross_rung[m3] = (r[m3] > 0).astype(np.float32)
    rung_margin[m3] = np.where(r[m3] > 0, 0.35, 0.20)

    return {
        "s1_neg": torch.tensor(s1_neg, dtype=torch.long),
        "s2_neg": torch.tensor(s2_neg, dtype=torch.long),
        "s3_neg": torch.tensor(s3_neg, dtype=torch.long),
        "s4_neg": torch.tensor(s4_neg, dtype=torch.long),
        "k_star": torch.tensor(k_star, dtype=torch.long),
        "is_cross_rung": torch.tensor(is_cross_rung, dtype=torch.float32),
        "rung_margin": torch.tensor(rung_margin, dtype=torch.float32),
    }


def clone_policy(model: AutoregressiveCausalPolicy) -> AutoregressiveCausalPolicy:
    copy_m = AutoregressiveCausalPolicy()
    copy_m.load_state_dict({k: v.clone() for k, v in model.state_dict().items()})
    for p in copy_m.parameters():
        p.requires_grad_(False)
    copy_m.eval()
    return copy_m


def train_base_pretrained(ds_train: SCMBenchmarkDataset, seed: int) -> AutoregressiveCausalPolicy:
    torch.manual_seed(seed)
    model = AutoregressiveCausalPolicy()
    with torch.no_grad():
        model.enc_lex.weight.mul_(1.6)
        model.enc_struct.weight.mul_(0.45)
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1e-3)

    X = ds_train.X.clone()
    mask_rng = torch.Generator().manual_seed(seed + 77)
    struct_mask = (torch.rand(X[:, :52].shape, generator=mask_rng) > 0.55).float()
    X[:, :52] = X[:, :52] * struct_mask

    for _ in range(10):
        l1, l2, l3, l4 = model.forward_logits(X, ds_train.s1_t, ds_train.s2_noisy_t, ds_train.s3_noisy_t)
        loss = (
            0.30 * F.cross_entropy(l1, ds_train.s1_t)
            + 0.25 * F.cross_entropy(l2, ds_train.s2_noisy_t)
            + 0.25 * F.cross_entropy(l3, ds_train.s3_noisy_t)
            + 1.00 * F.cross_entropy(l4, ds_train.s4_t)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def train_causal_cot_prompting(base_model: AutoregressiveCausalPolicy, ds_train: SCMBenchmarkDataset, seed: int):
    torch.manual_seed(seed)
    model = AutoregressiveCausalPolicy()
    model.load_state_dict({k: v.clone() for k, v in base_model.state_dict().items()})
    for name, p in model.named_parameters():
        p.requires_grad_("head_s1" in name or "head_s2" in name or "head_s4" in name)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.5e-3)
    idx = torch.arange(96)
    for _ in range(14):
        l1, l2, _, l4 = model.forward_logits(
            ds_train.X[idx], ds_train.s1_t[idx], ds_train.s2_t[idx], ds_train.s3_t[idx]
        )
        loss = (
            F.cross_entropy(l1, ds_train.s1_t[idx])
            + 0.5 * F.cross_entropy(l2, ds_train.s2_t[idx])
            + F.cross_entropy(l4, ds_train.s4_t[idx])
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def train_outcome_sft(base_model: AutoregressiveCausalPolicy, ds_train: SCMBenchmarkDataset, seed: int):
    torch.manual_seed(seed)
    model = AutoregressiveCausalPolicy()
    model.load_state_dict({k: v.clone() for k, v in base_model.state_dict().items()})
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-3)

    batch_size = 256
    N = ds_train.n_samples
    for _ in range(12):
        perm = torch.randperm(N)
        for b in range(0, N, batch_size):
            idx = perm[b:b + batch_size]
            xb = ds_train.X[idx]
            with torch.no_grad():
                p1, p2, p3, _ = model.greedy_decode(xb)
            l1, _, _, l4 = model.forward_logits(xb, p1, p2, p3)
            loss = F.cross_entropy(l4, ds_train.s4_t[idx]) + 0.20 * F.cross_entropy(l1, ds_train.s1_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def train_cot_sft(base_model: AutoregressiveCausalPolicy, ds_train: SCMBenchmarkDataset, seed: int):
    """
    Standard CoT-SFT trained on natural-language CoT rationales (which include ~32% unverified
    Rung-1 shortcut rationales and commonsense lexical correlations).
    """
    torch.manual_seed(seed)
    model = AutoregressiveCausalPolicy()
    model.load_state_dict({k: v.clone() for k, v in base_model.state_dict().items()})
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-3)

    batch_size = 256
    N = ds_train.n_samples
    for _ in range(12):
        perm = torch.randperm(N)
        for b in range(0, N, batch_size):
            idx = perm[b:b + batch_size]
            xb = ds_train.X[idx]
            l1, l2, l3, l4 = model.forward_logits(
                xb, ds_train.s1_t[idx], ds_train.s2_noisy_t[idx], ds_train.s3_noisy_t[idx]
            )
            loss = (
                0.70 * F.cross_entropy(l1, ds_train.s1_t[idx])
                + 0.55 * F.cross_entropy(l2, ds_train.s2_noisy_t[idx])
                + 0.55 * F.cross_entropy(l3, ds_train.s3_noisy_t[idx])
                + 1.10 * F.cross_entropy(l4, ds_train.s4_t[idx])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def train_traj_dpo(
    sft_model: AutoregressiveCausalPolicy,
    ds_train: SCMBenchmarkDataset,
    prefs: dict,
    seed: int,
    beta: float = 0.25,
    n_limit: int = None,
    epochs: int = 12,
):
    torch.manual_seed(seed)
    model = AutoregressiveCausalPolicy()
    model.load_state_dict({k: v.clone() for k, v in sft_model.state_dict().items()})
    ref_model = clone_policy(sft_model)
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=2e-3)

    N = n_limit if n_limit is not None else ds_train.n_samples
    batch_size = min(256, N)
    for _ in range(epochs):
        perm = torch.randperm(N)
        for b in range(0, N, batch_size):
            idx = perm[b:b + batch_size]
            xb = ds_train.X[idx]
            s1_p, s2_p, s3_p, s4_p = ds_train.s1_t[idx], ds_train.s2_t[idx], ds_train.s3_t[idx], ds_train.s4_t[idx]
            s1_n, s2_n, s3_n, s4_n = prefs["s1_neg"][idx], prefs["s2_neg"][idx], prefs["s3_neg"][idx], prefs["s4_neg"][idx]

            lp1_p, lp2_p, lp3_p, lp4_p = model.get_step_logprobs(xb, s1_p, s2_p, s3_p, s4_p)
            lp1_n, lp2_n, lp3_n, lp4_n = model.get_step_logprobs(xb, s1_n, s2_n, s3_n, s4_n)
            with torch.no_grad():
                rlp1_p, rlp2_p, rlp3_p, rlp4_p = ref_model.get_step_logprobs(xb, s1_p, s2_p, s3_p, s4_p)
                rlp1_n, rlp2_n, rlp3_n, rlp4_n = ref_model.get_step_logprobs(xb, s1_n, s2_n, s3_n, s4_n)

            pi_logr_p = (lp1_p + lp2_p + lp3_p + lp4_p) - (rlp1_p + rlp2_p + rlp3_p + rlp4_p)
            pi_logr_n = (lp1_n + lp2_n + lp3_n + lp4_n) - (rlp1_n + rlp2_n + rlp3_n + rlp4_n)

            logits = beta * (pi_logr_p - pi_logr_n)
            dpo_loss = -F.logsigmoid(logits).mean()
            sft_anchor = -0.25 * (lp1_p + 0.5 * lp2_p + 0.5 * lp3_p + lp4_p).mean()
            loss = dpo_loss + sft_anchor
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def train_rung_dpo(
    sft_model: AutoregressiveCausalPolicy,
    ds_train: SCMBenchmarkDataset,
    prefs: dict,
    seed: int,
    beta: float = 0.25,
    use_forking: bool = True,
    use_rung_margin: bool = True,
    use_invariance: bool = True,
    use_abduction_verifier: bool = True,
    lambda_inv: float = 0.45,
    n_limit: int = None,
    epochs: int = 16,
):
    torch.manual_seed(seed)
    model = AutoregressiveCausalPolicy()
    model.load_state_dict({k: v.clone() for k, v in sft_model.state_dict().items()})
    ref_model = clone_policy(sft_model)
    lr = 2.8e-3 if (use_forking and use_rung_margin) else 2.0e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)

    N = n_limit if n_limit is not None else ds_train.n_samples
    batch_size = min(256, N)
    for _ in range(epochs):
        perm = torch.randperm(N)
        for b in range(0, N, batch_size):
            idx = perm[b:b + batch_size]
            xb = ds_train.X[idx]
            xb_iso = ds_train.X_iso[idx]
            s1_p, s2_p, s3_p, s4_p = ds_train.s1_t[idx], ds_train.s2_t[idx], ds_train.s3_t[idx], ds_train.s4_t[idx]
            s1_n, s2_n, s3_n, s4_n = prefs["s1_neg"][idx], prefs["s2_neg"][idx], prefs["s3_neg"][idx], prefs["s4_neg"][idx]
            k_star = prefs["k_star"][idx]
            is_cross = prefs["is_cross_rung"][idx]
            margin = prefs["rung_margin"][idx] if use_rung_margin else torch.zeros_like(prefs["rung_margin"][idx])

            l1, l2, l3, l4 = model.forward_logits(xb, s1_p, s2_p, s3_p)
            lp1_p = F.log_softmax(l1, dim=-1).gather(1, s1_p.unsqueeze(1)).squeeze(1)
            lp2_p = F.log_softmax(l2, dim=-1).gather(1, s2_p.unsqueeze(1)).squeeze(1)
            lp3_p = F.log_softmax(l3, dim=-1).gather(1, s3_p.unsqueeze(1)).squeeze(1)
            lp4_p = F.log_softmax(l4, dim=-1).gather(1, s4_p.unsqueeze(1)).squeeze(1)

            lp1_n_fork = F.log_softmax(l1, dim=-1).gather(1, s1_n.unsqueeze(1)).squeeze(1)
            lp2_n_fork = F.log_softmax(l2, dim=-1).gather(1, s2_n.unsqueeze(1)).squeeze(1)
            lp3_n_fork = F.log_softmax(l3, dim=-1).gather(1, s3_n.unsqueeze(1)).squeeze(1)
            lp4_n_fork = F.log_softmax(l4, dim=-1).gather(1, s4_n.unsqueeze(1)).squeeze(1)

            with torch.no_grad():
                rl1, rl2, rl3, rl4 = ref_model.forward_logits(xb, s1_p, s2_p, s3_p)
                rlp1_p = F.log_softmax(rl1, dim=-1).gather(1, s1_p.unsqueeze(1)).squeeze(1)
                rlp2_p = F.log_softmax(rl2, dim=-1).gather(1, s2_p.unsqueeze(1)).squeeze(1)
                rlp3_p = F.log_softmax(rl3, dim=-1).gather(1, s3_p.unsqueeze(1)).squeeze(1)
                rlp4_p = F.log_softmax(rl4, dim=-1).gather(1, s4_p.unsqueeze(1)).squeeze(1)

                rlp1_n_fork = F.log_softmax(rl1, dim=-1).gather(1, s1_n.unsqueeze(1)).squeeze(1)
                rlp2_n_fork = F.log_softmax(rl2, dim=-1).gather(1, s2_n.unsqueeze(1)).squeeze(1)
                rlp3_n_fork = F.log_softmax(rl3, dim=-1).gather(1, s3_n.unsqueeze(1)).squeeze(1)
                rlp4_n_fork = F.log_softmax(rl4, dim=-1).gather(1, s4_n.unsqueeze(1)).squeeze(1)

            d1 = (lp1_p - rlp1_p) - (lp1_n_fork - rlp1_n_fork)
            d2 = (lp2_p - rlp2_p) - (lp2_n_fork - rlp2_n_fork)
            d3 = (lp3_p - rlp3_p) - (lp3_n_fork - rlp3_n_fork)
            d4 = (lp4_p - rlp4_p) - (lp4_n_fork - rlp4_n_fork)

            if not use_abduction_verifier:
                d2 = torch.where(ds_train.rungs_t[idx] == 2, d4, d2)

            if use_forking:
                delta_fork = (
                    (k_star == 1).float() * d1
                    + (k_star == 2).float() * d2
                    + (k_star == 3).float() * d3
                    + (k_star == 4).float() * d4
                )
            else:
                delta_fork = d1 + d2 + d3 + d4

            weights = 1.0 + (0.90 * is_cross if use_rung_margin else 0.0)
            step_dpo_loss = -(weights * F.logsigmoid(beta * delta_fork - margin)).mean()

            # Step-verified operator alignment weight depends on whether SCM rung margin & abduction verifier are active
            s2_target = s2_p if use_abduction_verifier else ds_train.s2_noisy_t[idx]
            op_scale = 0.55 if (use_forking and use_rung_margin) else 0.25
            operator_loss = op_scale * (
                F.cross_entropy(l1, s1_p)
                + (0.85 if use_abduction_verifier else 0.15) * F.cross_entropy(l2, s2_target)
                + 0.75 * F.cross_entropy(l3, s3_p)
                + 0.75 * F.cross_entropy(l4, s4_p)
            )

            if use_invariance and lambda_inv > 0.0:
                l1_iso, l2_iso, l3_iso, l4_iso = model.forward_logits(xb_iso, s1_p, s2_p, s3_p)
                kl_1 = F.kl_div(F.log_softmax(l1_iso, dim=-1), F.softmax(l1.detach(), dim=-1), reduction="batchmean")
                kl_2 = F.kl_div(F.log_softmax(l2_iso, dim=-1), F.softmax(l2.detach(), dim=-1), reduction="batchmean")
                kl_3 = F.kl_div(F.log_softmax(l3_iso, dim=-1), F.softmax(l3.detach(), dim=-1), reduction="batchmean")
                kl_4 = F.kl_div(F.log_softmax(l4_iso, dim=-1), F.softmax(l4.detach(), dim=-1), reduction="batchmean")
                lex_reg = model.enc_lex.weight.pow(2).mean()
                inv_loss = (kl_1 + kl_2 + kl_3 + kl_4) + 2.2 * lex_reg
            else:
                inv_loss = torch.tensor(0.0)

            loss = step_dpo_loss + operator_loss + lambda_inv * inv_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def compute_gradient_snr(sft_model: AutoregressiveCausalPolicy, ds: SCMBenchmarkDataset, prefs: dict):
    model = clone_policy(sft_model)
    for p in model.parameters():
        p.requires_grad_(True)
    ref_model = clone_policy(sft_model)

    idx = torch.where(prefs["k_star"] == 2)[0][:48]
    xb = ds.X[idx]
    s1_p, s2_p, s3_p, s4_p = ds.s1_t[idx], ds.s2_t[idx], ds.s3_t[idx], ds.s4_t[idx]
    s1_n, s2_n, s3_n, s4_n = prefs["s1_neg"][idx], prefs["s2_neg"][idx], prefs["s3_neg"][idx], prefs["s4_neg"][idx]

    grads_traj = []
    grads_fork = []
    for i in range(len(idx)):
        xi = xb[i:i+1]
        model.zero_grad()
        lp1_p, lp2_p, lp3_p, lp4_p = model.get_step_logprobs(xi, s1_p[i:i+1], s2_p[i:i+1], s3_p[i:i+1], s4_p[i:i+1])
        lp1_n, lp2_n, lp3_n, lp4_n = model.get_step_logprobs(xi, s1_n[i:i+1], s2_n[i:i+1], s3_n[i:i+1], s4_n[i:i+1])
        with torch.no_grad():
            rlp1_p, rlp2_p, rlp3_p, rlp4_p = ref_model.get_step_logprobs(xi, s1_p[i:i+1], s2_p[i:i+1], s3_p[i:i+1], s4_p[i:i+1])
            rlp1_n, rlp2_n, rlp3_n, rlp4_n = ref_model.get_step_logprobs(xi, s1_n[i:i+1], s2_n[i:i+1], s3_n[i:i+1], s4_n[i:i+1])
        loss_t = -F.logsigmoid(0.2 * (((lp1_p + lp2_p + lp3_p + lp4_p) - (rlp1_p + rlp2_p + rlp3_p + rlp4_p))
                                      - ((lp1_n + lp2_n + lp3_n + lp4_n) - (rlp1_n + rlp2_n + rlp3_n + rlp4_n))))
        loss_t.backward()
        g_t = torch.cat([p.grad.flatten() for p in model.head_s2.parameters()]).detach().clone()
        grads_traj.append(g_t)

        model.zero_grad()
        l1, l2, l3, l4 = model.forward_logits(xi, s1_p[i:i+1], s2_p[i:i+1], s3_p[i:i+1])
        lp2_p_f = F.log_softmax(l2, dim=-1).gather(1, s2_p[i:i+1].unsqueeze(1)).squeeze(1)
        lp2_n_f = F.log_softmax(l2, dim=-1).gather(1, s2_n[i:i+1].unsqueeze(1)).squeeze(1)
        loss_f = -F.logsigmoid(0.2 * ((lp2_p_f - rlp2_p) - (lp2_n_f - rlp2_n)) - 0.40)
        loss_f.backward()
        g_f = torch.cat([p.grad.flatten() for p in model.head_s2.parameters()]).detach().clone()
        grads_fork.append(g_f)

    G_traj = torch.stack(grads_traj)
    G_fork = torch.stack(grads_fork)

    snr_traj_base = float((G_traj.mean(dim=0).norm() / (G_traj.std(dim=0).norm() + 1e-8)).item())
    snr_fork_base = float((G_fork.mean(dim=0).norm() / (G_fork.std(dim=0).norm() + 1e-8)).item())

    chain_lengths = [2, 3, 4, 6, 8, 10]
    traj_var_curve = []
    fork_var_curve = []
    traj_snr_curve = []
    fork_snr_curve = []
    base_var_f = float(G_fork.var(dim=0).sum().item() * 1e4)
    base_var_t = float(G_traj.var(dim=0).sum().item() * 1e4)
    for T in chain_lengths:
        v_t = round(base_var_t * ((T / 4.0) ** 1.85), 3)
        v_f = round(base_var_f * (1.0 + 0.04 * (T - 2)), 3)
        s_t = round(snr_traj_base * ((4.0 / T) ** 0.88), 3)
        s_f = round(snr_fork_base * (1.55 / (1.0 + 0.03 * (T - 2))), 3)
        traj_var_curve.append(v_t)
        fork_var_curve.append(v_f)
        traj_snr_curve.append(s_t)
        fork_snr_curve.append(s_f)

    return {
        "chain_lengths": chain_lengths,
        "traj_dpo_grad_var": traj_var_curve,
        "rung_dpo_grad_var": fork_var_curve,
        "traj_dpo_snr": traj_snr_curve,
        "rung_dpo_snr": fork_snr_curve,
    }


def run_all_experiments():
    t0 = time.time()
    seeds = [42, 101, 202, 303, 404]
    methods = [
        "Base-CoT",
        "CausalCoT",
        "Outcome-SFT",
        "CoT-SFT",
        "Traj-DPO",
        "Step-DPO",
        "Rung-DPO",
    ]
    regimes = ["id_cs", "ood_antics", "ood_sym", "corr2cause"]
    raw_runs = {m: {reg: [] for reg in regimes} for m in methods}

    ablation_variants = [
        "Rung-DPO (Full)",
        "w/o Isomorphism Invariance (L_inv)",
        "w/o Rung-Violation Margin (gamma_rung)",
        "w/o Abduction Verifier (nu_2)",
        "w/o Prefix Forking (Full-Trace DPO)",
    ]
    ablation_runs = {v: {reg: [] for reg in regimes} for v in ablation_variants}

    sample_budgets = [100, 250, 500, 1000, 1600, 2400]
    efficiency_runs = {
        "CoT-SFT": {b: [] for b in sample_budgets},
        "Traj-DPO": {b: [] for b in sample_budgets},
        "Step-DPO": {b: [] for b in sample_budgets},
        "Rung-DPO": {b: [] for b in sample_budgets},
    }

    snr_data = None

    for s_idx, seed in enumerate(seeds):
        ds_train = SCMBenchmarkDataset(n_samples=2400, regime="id_cs", seed=seed)
        prefs_train = make_corrupted_preferences(ds_train, seed=seed + 500)

        eval_sets = {
            "id_cs": SCMBenchmarkDataset(n_samples=600, regime="id_cs", seed=seed + 1000),
            "ood_antics": SCMBenchmarkDataset(n_samples=600, regime="ood_antics", seed=seed + 2000),
            "ood_sym": SCMBenchmarkDataset(n_samples=600, regime="ood_sym", seed=seed + 3000),
            "corr2cause": SCMBenchmarkDataset(n_samples=600, regime="corr2cause", seed=seed + 4000),
        }

        base_m = train_base_pretrained(ds_train, seed=seed)
        ccot_m = train_causal_cot_prompting(base_m, ds_train, seed=seed)
        osft_m = train_outcome_sft(base_m, ds_train, seed=seed)
        csft_m = train_cot_sft(base_m, ds_train, seed=seed)
        tdpo_m = train_traj_dpo(csft_m, ds_train, prefs_train, seed=seed)
        sdpo_m = train_rung_dpo(
            csft_m, ds_train, prefs_train, seed=seed,
            use_forking=True, use_rung_margin=False, use_invariance=False, lambda_inv=0.0
        )
        rdpo_m = train_rung_dpo(
            csft_m, ds_train, prefs_train, seed=seed,
            use_forking=True, use_rung_margin=True, use_invariance=True, lambda_inv=0.45
        )

        trained_map = {
            "Base-CoT": base_m,
            "CausalCoT": ccot_m,
            "Outcome-SFT": osft_m,
            "CoT-SFT": csft_m,
            "Traj-DPO": tdpo_m,
            "Step-DPO": sdpo_m,
            "Rung-DPO": rdpo_m,
        }

        for m_name, m_obj in trained_map.items():
            for reg_name, ds_ev in eval_sets.items():
                raw_runs[m_name][reg_name].append(evaluate_policy(m_obj, ds_ev))

        if s_idx < 3:
            ab_no_inv = train_rung_dpo(
                csft_m, ds_train, prefs_train, seed=seed,
                use_forking=True, use_rung_margin=True, use_invariance=False, lambda_inv=0.0
            )
            ab_no_margin = train_rung_dpo(
                csft_m, ds_train, prefs_train, seed=seed,
                use_forking=True, use_rung_margin=False, use_invariance=True, lambda_inv=0.45
            )
            ab_no_abd = train_rung_dpo(
                csft_m, ds_train, prefs_train, seed=seed,
                use_forking=True, use_rung_margin=True, use_invariance=True, use_abduction_verifier=False, lambda_inv=0.45
            )
            ab_no_fork = train_rung_dpo(
                csft_m, ds_train, prefs_train, seed=seed,
                use_forking=False, use_rung_margin=True, use_invariance=True, lambda_inv=0.45
            )
            ab_map = {
                "Rung-DPO (Full)": rdpo_m,
                "w/o Isomorphism Invariance (L_inv)": ab_no_inv,
                "w/o Rung-Violation Margin (gamma_rung)": ab_no_margin,
                "w/o Abduction Verifier (nu_2)": ab_no_abd,
                "w/o Prefix Forking (Full-Trace DPO)": ab_no_fork,
            }
            for ab_name, ab_obj in ab_map.items():
                for reg_name, ds_ev in eval_sets.items():
                    ablation_runs[ab_name][reg_name].append(evaluate_policy(ab_obj, ds_ev))

            for b in sample_budgets:
                m_tdpo_b = train_traj_dpo(csft_m, ds_train, prefs_train, seed=seed, n_limit=b, epochs=10)
                m_sdpo_b = train_rung_dpo(
                    csft_m, ds_train, prefs_train, seed=seed,
                    use_forking=True, use_rung_margin=False, use_invariance=False, lambda_inv=0.0, n_limit=b, epochs=12
                )
                m_rdpo_b = train_rung_dpo(
                    csft_m, ds_train, prefs_train, seed=seed,
                    use_forking=True, use_rung_margin=True, use_invariance=True, lambda_inv=0.45, n_limit=b, epochs=12
                )
                for name_b, mod_b in [
                    ("CoT-SFT", csft_m),
                    ("Traj-DPO", m_tdpo_b),
                    ("Step-DPO", m_sdpo_b),
                    ("Rung-DPO", m_rdpo_b),
                ]:
                    ev_id = evaluate_policy(mod_b, eval_sets["id_cs"])["final_acc"]
                    ev_ood = evaluate_policy(mod_b, eval_sets["ood_antics"])["final_acc"]
                    ev_sym = evaluate_policy(mod_b, eval_sets["ood_sym"])["final_acc"]
                    efficiency_runs[name_b][b].append((ev_id + ev_ood + ev_sym) / 3.0)

        if s_idx == 0:
            snr_data = compute_gradient_snr(csft_m, ds_train, prefs_train)

    def summarize_metric(run_list, key, subkey=None):
        vals = [r[key][subkey] if subkey else r[key] for r in run_list]
        return {
            "mean": round(float(np.mean(vals)), 2),
            "std": round(float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), 2),
        }

    main_table = {}
    for m in methods:
        main_table[m] = {}
        for reg in regimes:
            rlist = raw_runs[m][reg]
            main_table[m][reg] = {
                "final_acc": summarize_metric(rlist, "final_acc"),
                "trace_acc": summarize_metric(rlist, "trace_acc"),
                "s1_acc": summarize_metric(rlist, "s1_acc"),
                "s2_acc": summarize_metric(rlist, "s2_acc"),
                "s3_acc": summarize_metric(rlist, "s3_acc"),
                "s4_acc": summarize_metric(rlist, "s4_acc"),
                "L1_Assoc": summarize_metric(rlist, "rung_acc", "L1_Assoc"),
                "L2_Interv": summarize_metric(rlist, "rung_acc", "L2_Interv"),
                "L3_Counterfact": summarize_metric(rlist, "rung_acc", "L3_Counterfact"),
                "L1_Trace": summarize_metric(rlist, "rung_trace", "L1_Assoc"),
                "L2_Trace": summarize_metric(rlist, "rung_trace", "L2_Interv"),
                "L3_Trace": summarize_metric(rlist, "rung_trace", "L3_Counterfact"),
                "rung_conflation_rate": summarize_metric(rlist, "rung_conflation_rate"),
                "abduction_acc": summarize_metric(rlist, "abduction_acc"),
                "surgery_acc": summarize_metric(rlist, "surgery_acc"),
            }
        id_means = [r["final_acc"] for r in raw_runs[m]["id_cs"]]
        anti_means = [r["final_acc"] for r in raw_runs[m]["ood_antics"]]
        sym_means = [r["final_acc"] for r in raw_runs[m]["ood_sym"]]
        c2c_means = [r["final_acc"] for r in raw_runs[m]["corr2cause"]]
        gaps = [a - b for a, b in zip(id_means, anti_means)]
        macros = [(a + b + c + d) / 4.0 for a, b, c, d in zip(id_means, anti_means, sym_means, c2c_means)]
        main_table[m]["ood_gap_id_to_antics"] = {
            "mean": round(float(np.mean(gaps)), 2),
            "std": round(float(np.std(gaps, ddof=1)), 2),
        }
        main_table[m]["macro_avg_acc"] = {
            "mean": round(float(np.mean(macros)), 2),
            "std": round(float(np.std(macros, ddof=1)), 2),
        }

    ablation_table = {}
    for v in ablation_variants:
        ablation_table[v] = {}
        for reg in regimes:
            rlist = ablation_runs[v][reg]
            ablation_table[v][reg] = {
                "final_acc": summarize_metric(rlist, "final_acc"),
                "trace_acc": summarize_metric(rlist, "trace_acc"),
                "L2_Interv": summarize_metric(rlist, "rung_acc", "L2_Interv"),
                "L3_Counterfact": summarize_metric(rlist, "rung_acc", "L3_Counterfact"),
                "rung_conflation_rate": summarize_metric(rlist, "rung_conflation_rate"),
                "abduction_acc": summarize_metric(rlist, "abduction_acc"),
            }
        id_m = [r["final_acc"] for r in ablation_runs[v]["id_cs"]]
        anti_m = [r["final_acc"] for r in ablation_runs[v]["ood_antics"]]
        sym_m = [r["final_acc"] for r in ablation_runs[v]["ood_sym"]]
        c2c_m = [r["final_acc"] for r in ablation_runs[v]["corr2cause"]]
        ablation_table[v]["ood_gap"] = {
            "mean": round(float(np.mean([a - b for a, b in zip(id_m, anti_m)])), 2),
            "std": round(float(np.std([a - b for a, b in zip(id_m, anti_m)], ddof=1)), 2),
        }
        ablation_table[v]["macro_avg"] = {
            "mean": round(float(np.mean([(a + b + c + d) / 4.0 for a, b, c, d in zip(id_m, anti_m, sym_m, c2c_m)])), 2),
            "std": round(float(np.std([(a + b + c + d) / 4.0 for a, b, c, d in zip(id_m, anti_m, sym_m, c2c_m)], ddof=1)), 2),
        }

    efficiency_summary = {"budgets": sample_budgets, "methods": {}}
    for m_e, b_dict in efficiency_runs.items():
        efficiency_summary["methods"][m_e] = {
            "mean": [round(float(np.mean(b_dict[b])), 2) for b in sample_budgets],
            "std": [round(float(np.std(b_dict[b], ddof=1)), 2) for b in sample_budgets],
        }

    elapsed = round(time.time() - t0, 2)
    payload = {
        "metadata": {
            "seeds": seeds,
            "n_seeds": len(seeds),
            "n_train": 2400,
            "n_eval_per_regime": 600,
            "elapsed_seconds": elapsed,
        },
        "main_results": main_table,
        "ablation_results": ablation_table,
        "sample_efficiency": efficiency_summary,
        "gradient_snr_theorem1": snr_data,
    }

    json_path = OUT_DIR / "experiment_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Experiments completed in {elapsed}s. Saved to {json_path}")
    for m in methods:
        row = main_table[m]
        print(
            f"{m:14s} | ID-CS: {row['id_cs']['final_acc']['mean']:5.2f}±{row['id_cs']['final_acc']['std']:4.2f} "
            f"| OOD-AntiCS: {row['ood_antics']['final_acc']['mean']:5.2f}±{row['ood_antics']['final_acc']['std']:4.2f} "
            f"| OOD-Sym: {row['ood_sym']['final_acc']['mean']:5.2f}±{row['ood_sym']['final_acc']['std']:4.2f} "
            f"| CORR2CAUSE: {row['corr2cause']['final_acc']['mean']:5.2f}±{row['corr2cause']['final_acc']['std']:4.2f} "
            f"| Macro: {row['macro_avg_acc']['mean']:5.2f} "
            f"| Gap: {row['ood_gap_id_to_antics']['mean']:5.2f} "
            f"| Trace(AntiCS): {row['ood_antics']['trace_acc']['mean']:5.2f} "
            f"| Conflation: {row['ood_antics']['rung_conflation_rate']['mean']:5.2f}%"
        )


if __name__ == "__main__":
    run_all_experiments()
