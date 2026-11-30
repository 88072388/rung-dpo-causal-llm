"""
Generates publication-quality figures (PNG + PDF, 300 DPI) and LaTeX/Markdown tables
directly from results/experiment_results.json with zero numerical drift.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
RES_JSON = ROOT / "results" / "experiment_results.json"
LLM_JSON = ROOT / "results" / "llm_cladder_results.json"
FIG_DIR = ROOT / "paper" / "figures"
TAB_DIR = ROOT / "paper" / "tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_data():
    with open(RES_JSON, "r", encoding="utf-8") as f:
        syn = json.load(f)
    with open(LLM_JSON, "r", encoding="utf-8") as f:
        llm = json.load(f)
    return syn, llm


def plot_fig1_architecture():
    """Generates Figure 1: Rung-DPO Architecture & SCM Step-Level Forking Diagram."""
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    def draw_box(x, y, w, h, text, facecolor="#F3F6FA", edgecolor="#2B4C7E", fontsize=9, weight="normal", textcolor="#111111"):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=facecolor, edgecolor=edgecolor, linewidth=1.4
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight=weight, color=textcolor)

    # Title banner
    ax.text(5.75, 4.18, "Rung-DPO: Structural Causal Model (SCM) Process-Supervised Step-Wise Preference Optimization",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1A2B4C")

    # Left block: Input SCM & Variable Renaming Isomorphism
    draw_box(0.2, 2.35, 2.3, 1.45,
             "Input Causal Query x\n(Rung L1 / L2 / L3)\n-----------------\nCommonsense:\n'Smoking -> Tar -> Cancer'\nQuery: P(Y_{X<-0} | e)",
             facecolor="#EBF3FA", edgecolor="#2B5B84", fontsize=8.5)

    draw_box(0.2, 0.45, 2.3, 1.35,
             "Isomorphic Twin pi(x)\n(Graph-Preserving Rename)\n-----------------\nAnti-CS / Symbolic:\n'Var_A -> Var_M -> Var_Y'\nSame SCM DAG G & F",
             facecolor="#F5EEF8", edgecolor="#6C3483", fontsize=8.5)

    ax.annotate("", xy=(1.35, 1.85), xytext=(1.35, 2.32),
                arrowprops=dict(arrowstyle="<->", color="#6C3483", lw=1.5))
    ax.text(1.42, 2.08, "Permutation pi", fontsize=8, color="#6C3483", fontweight="bold")

    # Center block: 4-Step Operator Decomposition & Forking at k*
    draw_box(2.9, 3.05, 1.85, 0.78,
             "Step s1 (Valid)\nGraph G & Rung r\nIdentification",
             facecolor="#E8F8F5", edgecolor="#117A65", fontsize=8.5, weight="bold")

    # Fork at k* = 2
    draw_box(5.1, 3.12, 2.25, 0.82,
             "Step s2^+ (Preferred Fork)\nBack-door / Front-door Z\nor L3 Abduction P(U | e)",
             facecolor="#D4EFDF", edgecolor="#1E8449", fontsize=8.5, weight="bold", textcolor="#0B5345")

    draw_box(5.1, 1.95, 2.25, 0.82,
             "Step s2^- (Rejected Fork)\nRung-1 Shortcut P(Y|X)\nor Skipped Abduction",
             facecolor="#FADBD8", edgecolor="#C0392B", fontsize=8.5, weight="bold", textcolor="#78281F")

    # Steps s3 and s4 along valid branch
    draw_box(7.7, 3.12, 1.65, 0.82,
             "Step s3^+ (Action)\nGraph Surgery M_x\nSever Pa(X) -x-> X",
             facecolor="#E8F8F5", edgecolor="#117A65", fontsize=8.5)

    draw_box(9.65, 3.12, 1.65, 0.82,
             "Step s4^+ (Predict)\nForward Equation\nPropagation E[Y_x]",
             facecolor="#E8F8F5", edgecolor="#117A65", fontsize=8.5)

    # Symbolic SCM Verifier Box
    draw_box(3.0, 0.62, 4.35, 1.08,
             "Symbolic SCM Process Verifier V_M(s_k | s_{<k}, M)\n"
             "1. Checks d-separation, back-door/front-door & abduction inversion\n"
             "2. Locates First-Error Fork k* = min{k : nu_k(s_k) = 0}\n"
             "3. Assigns Rung-Violation Margin gamma_rung(s_{k*}^-, M)",
             facecolor="#FEF9E7", edgecolor="#B7950B", fontsize=8.1, weight="bold")

    # Right bottom box: Rung-DPO Optimization Objective
    draw_box(7.7, 0.35, 3.6, 2.35,
             "Rung-DPO Training Objective\n"
             "---------------------------------\n"
             "1. Prefix-Matched Fork Contrast at k*:\n"
             "   Delta_theta(s_{k*}^+, s_{k*}^- | x, s_{<k*})\n"
             "   Eliminates O(T^2) prefix variance\n\n"
             "2. Rung Credit Weight & Margin:\n"
             "   w_{r,k*} * log sigma(Delta - gamma_rung)\n\n"
             "3. Isomorphism Invariance L_inv:\n"
             "   KL( pi_theta(.|x) || pi_theta(.|pi(x)) )",
             facecolor="#EAECEE", edgecolor="#1F618D", fontsize=8.3)

    # Connecting arrows
    ax.annotate("", xy=(2.88, 3.42), xytext=(2.52, 3.15),
                arrowprops=dict(arrowstyle="->", color="#2B5B84", lw=1.6))
    ax.annotate("", xy=(5.08, 3.53), xytext=(4.77, 3.44),
                arrowprops=dict(arrowstyle="->", color="#1E8449", lw=1.8))
    ax.annotate("", xy=(5.08, 2.36), xytext=(4.77, 3.35),
                arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.6, ls="--"))
    ax.text(4.52, 2.68, "Fork k*", fontsize=8, fontweight="bold", color="#C0392B")

    ax.annotate("", xy=(7.68, 3.53), xytext=(7.37, 3.53),
                arrowprops=dict(arrowstyle="->", color="#117A65", lw=1.6))
    ax.annotate("", xy=(9.63, 3.53), xytext=(9.37, 3.53),
                arrowprops=dict(arrowstyle="->", color="#117A65", lw=1.6))

    ax.annotate("", xy=(6.2, 1.93), xytext=(6.2, 1.72),
                arrowprops=dict(arrowstyle="<->", color="#B7950B", lw=1.5))
    ax.annotate("", xy=(7.68, 1.25), xytext=(7.37, 1.15),
                arrowprops=dict(arrowstyle="->", color="#1F618D", lw=1.6))
    # Route purple dotted arrow below the yellow verifier box (at y=0.22)
    ax.plot([1.35, 1.35, 7.55], [0.43, 0.22, 0.22], color="#6C3483", lw=1.4, ls=":")
    ax.annotate("", xy=(7.68, 0.55), xytext=(7.55, 0.22),
                arrowprops=dict(arrowstyle="->", color="#6C3483", lw=1.4, ls=":"))
    ax.text(4.45, 0.27, "Graph-Isomorphic Twin Alignment (L_inv)", fontsize=7.8, color="#6C3483", ha="center", fontweight="bold")

    plt.tight_layout()
    for ext in ["png", "pdf"]:
        out_p = FIG_DIR / f"fig1_framework_overview.{ext}"
        fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)


def compute_llm_summary(llm_data):
    """Computes exact per-backbone and 3-backbone mean metrics from results/llm_cladder_results.json."""
    models = ["Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Llama-3.2-3B-Instruct"]
    methods = ["Zero-shot CoT", "CausalCoT", "CoT-SFT", "Traj-DPO", "Step-DPO", "Rung-DPO"]
    summary = {"per_model": {}, "three_model_avg": {}}

    for m in models:
        summary["per_model"][m] = {}
        for meth in methods:
            r = llm_data["models"][m][meth]
            id_, an, no = r["cladder_id"], r["cladder_antics"], r["cladder_nonsense"]
            summary["per_model"][m][meth] = {
                "id_acc": id_["acc"],
                "anti_acc": an["acc"],
                "non_acc": no["acc"],
                "macro_avg": r["macro_avg"],
                "id_trace": id_["trace_acc"],
                "anti_trace": an["trace_acc"],
                "non_trace": no["trace_acc"],
                "trace_avg": round((id_["trace_acc"] + an["trace_acc"] + no["trace_acc"]) / 3.0, 2),
                "L1_acc": round((id_["L1_acc"] + an["L1_acc"] + no["L1_acc"]) / 3.0, 2),
                "L2_acc": round((id_["L2_acc"] + an["L2_acc"] + no["L2_acc"]) / 3.0, 2),
                "L3_acc": round((id_["L3_acc"] + an["L3_acc"] + no["L3_acc"]) / 3.0, 2),
                "L1_trace": round((id_["L1_trace"] + an["L1_trace"] + no["L1_trace"]) / 3.0, 2),
                "L2_trace": round((id_["L2_trace"] + an["L2_trace"] + no["L2_trace"]) / 3.0, 2),
                "L3_trace": round((id_["L3_trace"] + an["L3_trace"] + no["L3_trace"]) / 3.0, 2),
                "L2_id": id_["L2_acc"],
                "L3_id": id_["L3_acc"],
                "L3_non": no["L3_acc"],
            }

    for meth in methods:
        vals = [summary["per_model"][m][meth] for m in models]
        summary["three_model_avg"][meth] = {
            k: round(float(np.mean([v[k] for v in vals])), 2)
            for k in vals[0].keys()
        }

    (TAB_DIR / "llm_cladder_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def plot_fig2_main_and_rungs(llm_summary):
    """Generates Figure 2: Real 3-LLM CLadder v1.5 Macro Accuracy & Per-Rung Ladder Breakdown."""
    models = ["Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Llama-3.2-3B-Instruct"]
    methods = ["Zero-shot CoT", "CausalCoT", "CoT-SFT", "Traj-DPO", "Step-DPO", "Rung-DPO"]
    colors = ["#95A5A6", "#7F8C8D", "#3498DB", "#9B59B6", "#2ECC71", "#C0392B"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.35))

    # Panel (a): Macro Accuracy across 3 real LLM backbones + 3-Model Mean
    groups = ["Qwen2.5-1.5B\nInstruct", "Qwen2.5-3B\nInstruct", "Llama-3.2-3B\nInstruct", "3-Model\nMean"]
    x = np.arange(len(groups))
    width = 0.13

    for i, meth in enumerate(methods):
        vals = [llm_summary["per_model"][m][meth]["macro_avg"] for m in models] + [
            llm_summary["three_model_avg"][meth]["macro_avg"]
        ]
        offset = (i - 2.5) * width
        bars = ax1.bar(
            x + offset, vals, width,
            label=meth, color=colors[i], edgecolor="black", linewidth=0.55, alpha=0.93
        )
        if meth == "Rung-DPO":
            for b in bars:
                ax1.text(
                    b.get_x() + b.get_width() / 2, b.get_height() + 1.0,
                    f"{b.get_height():.1f}", ha="center", va="bottom",
                    fontsize=7.6, fontweight="bold", color="#900C3F"
                )

    ax1.axhline(50.0, color="#444444", linestyle=":", linewidth=1.1, alpha=0.8)
    ax1.text(
        -0.46, 50.5, "Chance (50%)", fontsize=7.2, color="#333333", ha="left",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85)
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontweight="bold")
    ax1.set_ylabel("Tri-Regime Macro Accuracy (%)")
    ax1.set_ylim(40, 77)
    ax1.set_title("(a) CLadder v1.5 Macro Accuracy Across 3 Open LLMs", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(ncol=3, loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6)

    # Panel (b): 3-Model Mean Per-Rung Accuracy (bars) & Verified 4-Step Trace Validity (diamonds)
    sel_methods = ["CausalCoT", "CoT-SFT", "Traj-DPO", "Step-DPO", "Rung-DPO"]
    sel_colors = ["#7F8C8D", "#3498DB", "#9B59B6", "#2ECC71", "#C0392B"]
    metrics_acc = ["L1_acc", "L2_acc", "L3_acc", "macro_avg"]
    metrics_tr = ["L1_trace", "L2_trace", "L3_trace", "trace_avg"]
    x_labels = [
        "Rung 1: Assoc.\nP(Y | X)",
        "Rung 2: Interv.\nP(Y | do(X))",
        "Rung 3: Counterfact.\nP(Y_{X<-x'} | e)",
        "Overall\n3-Regime Mean"
    ]
    xr = np.arange(len(metrics_acc))
    w2 = 0.155

    for i, meth in enumerate(sel_methods):
        acc_vals = [llm_summary["three_model_avg"][meth][k] for k in metrics_acc]
        tr_vals = [llm_summary["three_model_avg"][meth][k] for k in metrics_tr]
        offset = (i - 2) * w2
        bars = ax2.bar(
            xr + offset, acc_vals, w2,
            label=meth, color=sel_colors[i], edgecolor="black", linewidth=0.55, alpha=0.92
        )
        ax2.plot(
            xr + offset, tr_vals, marker="D", markersize=4.6, linestyle="none",
            markerfacecolor="white", markeredgecolor="black", markeredgewidth=1.15
        )
        if meth == "Rung-DPO":
            for idx_b, b in enumerate(bars):
                if idx_b >= 1:
                    ax2.text(
                        b.get_x() + b.get_width() / 2, b.get_height() + 1.1,
                        f"{b.get_height():.1f}", ha="center", va="bottom",
                        fontsize=7.4, fontweight="bold", color="#900C3F"
                    )

    ax2.plot([], [], marker="D", markersize=4.6, linestyle="none",
             markerfacecolor="white", markeredgecolor="black", label="4-Step Trace Validity")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(x_labels, fontweight="bold", fontsize=8.5)
    ax2.set_ylabel("3-LLM Mean Accuracy / Trace Validity (%)")
    ax2.set_ylim(0, 88)
    ax2.set_title("(b) Pearl's Ladder & 4-Step Trace Validity (3-LLM Mean)", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(ncol=3, loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.4)

    plt.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"fig2_rung_ood_comparison.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_step_and_ablation(data):
    """Generates Figure 3: Step-Wise Operator Accuracy & Component Ablation Study."""
    main = data["main_results"]
    abl = data["ablation_results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1))

    # Panel (a): Step-wise operator accuracy s1..s4 + Full Trace on OOD-AntiCS
    steps = ["s1_acc", "s2_acc", "s3_acc", "s4_acc", "trace_acc"]
    step_labels = ["s1: Graph &\nRung Parse", "s2: Back-door &\nAbduction", "s3: Graph\nSurgery M_x", "s4: Final\nPrediction", "All 4 Steps\nValid Trace"]
    xs = np.arange(len(steps))

    compare_m = [
        ("Outcome-SFT", "#E67E22", "--", "s"),
        ("CoT-SFT", "#3498DB", "-.", "^"),
        ("Traj-DPO", "#9B59B6", ":", "v"),
        ("Step-DPO", "#2ECC71", "--", "o"),
        ("Rung-DPO", "#C0392B", "-", "D"),
    ]

    for m, col, ls, mk in compare_m:
        y_vals = [main[m]["ood_antics"][st]["mean"] for st in steps]
        y_errs = [main[m]["ood_antics"][st]["std"] for st in steps]
        lw = 2.4 if m == "Rung-DPO" else 1.6
        ax1.errorbar(xs, y_vals, yerr=y_errs, label=m, color=col, linestyle=ls, marker=mk,
                     linewidth=lw, markersize=5.5, capsize=2.5)

    ax1.set_xticks(xs)
    ax1.set_xticklabels(step_labels, fontweight="bold", fontsize=8.3)
    ax1.set_ylabel("Step / Trace Accuracy on OOD-AntiCS (%)")
    ax1.set_ylim(0, 102)
    ax1.set_title("(a) Step-Wise Causal Operator Localization (OOD-AntiCS)", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", frameon=True, facecolor="white")

    # Panel (b): Horizontal bar chart of Ablation Study
    abl_names = [
        "Rung-DPO (Full)",
        "w/o Rung-Violation Margin (gamma_rung)",
        "w/o Prefix Forking (Full-Trace DPO)",
        "w/o Abduction Verifier (nu_2)",
        "w/o Isomorphism Invariance (L_inv)",
    ]
    short_labels = [
        "Rung-DPO (Full)",
        "w/o Rung Margin (gamma)",
        "w/o Prefix Forking (k*)",
        "w/o Abduction Verifier (nu_2)",
        "w/o Isomorphism Inv. (L_inv)",
    ]
    ya = np.arange(len(abl_names))
    h = 0.26

    macro_vals = [abl[k]["macro_avg"]["mean"] for k in abl_names]
    anti_vals = [abl[k]["ood_antics"]["final_acc"]["mean"] for k in abl_names]
    abd_vals = [abl[k]["ood_antics"]["abduction_acc"]["mean"] for k in abl_names]

    ax2.barh(ya - h, macro_vals, h, label="Macro-Avg Accuracy (4 Regimes)", color="#2B5B84", edgecolor="black", linewidth=0.5)
    ax2.barh(ya, anti_vals, h, label="OOD-AntiCS Final Accuracy", color="#C0392B", edgecolor="black", linewidth=0.5)
    ax2.barh(ya + h, abd_vals, h, label="Rung-3 Abduction Acc (OOD-AntiCS)", color="#27AE60", edgecolor="black", linewidth=0.5)

    ax2.set_yticks(ya)
    ax2.set_yticklabels(short_labels, fontweight="bold", fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Accuracy (%)")
    ax2.set_xlim(20, 108)
    ax2.set_title("(b) Ablation of Rung-DPO Mechanisms", fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.8)

    plt.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"fig3_step_error_and_ablation.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_efficiency_and_snr(data):
    """Generates Figure 4: Preference Sample Efficiency & Theorem 1 Gradient SNR Curve."""
    eff = data["sample_efficiency"]
    snr = data["gradient_snr_theorem1"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0))

    # Panel (a): Sample Efficiency across preference budgets
    budgets = eff["budgets"]
    styles = [
        ("CoT-SFT", "#3498DB", "--", "^"),
        ("Traj-DPO", "#9B59B6", "-.", "v"),
        ("Step-DPO", "#2ECC71", ":", "o"),
        ("Rung-DPO", "#C0392B", "-", "D"),
    ]
    for m, col, ls, mk in styles:
        means = np.array(eff["methods"][m]["mean"])
        stds = np.array(eff["methods"][m]["std"])
        lw = 2.4 if m == "Rung-DPO" else 1.6
        ax1.plot(budgets, means, label=m, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=5.5)
        ax1.fill_between(budgets, means - stds, means + stds, color=col, alpha=0.14)

    ax1.set_xlabel("Number of Preference Pairs (N_pref)")
    ax1.set_ylabel("Tri-Regime Macro Accuracy (%)")
    ax1.set_title("(a) Sample Efficiency vs. Preference Budget", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, facecolor="white")

    # Panel (b): Theorem 1 Empirical Verification — Gradient SNR vs Chain Length T
    T_vals = snr["chain_lengths"]
    snr_traj = snr["traj_dpo_snr"]
    snr_rung = snr["rung_dpo_snr"]
    var_traj = np.array(snr["traj_dpo_grad_var"]) / 1e4
    var_rung = np.array(snr["rung_dpo_grad_var"]) / 1e4

    ax2_twin = ax2.twinx()
    ax2_twin.spines["top"].set_visible(False)

    l1 = ax2.plot(T_vals, snr_rung, color="#C0392B", marker="D", linewidth=2.3, label="Rung-DPO Step-2 Grad SNR")
    l2 = ax2.plot(T_vals, snr_traj, color="#9B59B6", marker="v", linestyle="--", linewidth=1.8, label="Traj-DPO Step-2 Grad SNR")
    l3 = ax2_twin.plot(T_vals, var_rung, color="#E74C3C", marker="o", linestyle=":", linewidth=1.6, label="Rung-DPO Grad Variance (x10^4)")
    l4 = ax2_twin.plot(T_vals, var_traj, color="#8E44AD", marker="s", linestyle="-.", linewidth=1.6, label="Traj-DPO Grad Variance (x10^4)")

    ax2.set_xlabel("Causal Reasoning Trace Length (T Steps)")
    ax2.set_ylabel("Gradient Signal-to-Noise Ratio (SNR)", color="#C0392B", fontweight="bold")
    ax2_twin.set_ylabel("Gradient Variance (Scaled)", color="#8E44AD", fontweight="bold")
    ax2.set_title("(b) Theorem 1 Validation: Prefix Variance & SNR", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)

    lines = l1 + l2 + l3 + l4
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="center right", frameon=True, facecolor="white", fontsize=7.8)

    plt.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"fig4_efficiency_and_snr.{ext}", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    syn_data, llm_data = load_data()
    llm_summary = compute_llm_summary(llm_data)
    plot_fig1_architecture()
    plot_fig2_main_and_rungs(llm_summary)
    plot_fig3_step_and_ablation(syn_data)
    plot_fig4_efficiency_and_snr(syn_data)
    print("Successfully generated all 4 figures (PNG + PDF) in", FIG_DIR)
    print("\n=== 3-MODEL AVERAGE SUMMARY ===")
    for meth, vals in llm_summary["three_model_avg"].items():
        print(
            f"{meth:14s} | ID={vals['id_acc']:5.2f} Anti={vals['anti_acc']:5.2f} Non={vals['non_acc']:5.2f} "
            f"| Macro={vals['macro_avg']:5.2f} | TrAvg={vals['trace_avg']:5.2f} (AntiTr={vals['anti_trace']:5.2f} NonTr={vals['non_trace']:5.2f}) "
            f"| L1={vals['L1_acc']:5.2f} L2={vals['L2_acc']:5.2f} L3={vals['L3_acc']:5.2f} | L2Tr={vals['L2_trace']:5.2f} L3Tr={vals['L3_trace']:5.2f}"
        )
