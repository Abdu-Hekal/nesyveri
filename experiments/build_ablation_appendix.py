"""Build the figures and tables of the isolated scaling ablations.

Reads, from results/figures/data/:
  all_results.csv             per-run certified fractions and wall time (experiments A, A2, B)
  bound_stats.csv             per-run bound-width quantiles
  logit_widths.csv            CROWN widths of the CNN logits
  clg_bound_widths_mnist.csv  per-transition baseline and CLG widths
  sat_path_dominance.csv      actual vs SAT-path-predicted bounds
Writes results/figures/gen/ablation_{automaton,alphabet}.pdf and results/tables/ablation/*.tex.
Figure styling follows _common.try_matplotlib_plot_two_panels.
"""
from __future__ import annotations

import csv
import math
import sys
from statistics import mean, median
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
FD = REPO / "results" / "figures" / "data"
DATA = FD / "all_results.csv"
GEN = REPO / "results" / "figures" / "gen"
TAB = REPO / "results" / "tables" / "ablation"
HEADER = "% Auto-generated --- experiments/build_ablation_appendix.py\n"

RC = {
    "figure.dpi": 150, "savefig.dpi": 300,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
    "axes.linewidth": 0.9, "grid.linewidth": 0.55, "lines.linewidth": 1.5,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "pdf.fonttype": 42, "ps.fonttype": 42,
}
VARIANTS = {
    "Baseline (recursive)": {"color": "#0072B2", "marker": "o", "markersize": 5.0},
    "CLG (recursive)": {"color": "#E69F00", "marker": "s", "markersize": 5.0},
    "CLG temporal-op": {"color": "#CC79A7", "marker": "D", "markersize": 4.5},
}
ARMS = [
    ("expB_K6", r"$K{=}6$, fan-in 1", "#009E73", "o"),
    ("expB_K36_fanin1", r"$K{=}36$, fan-in 1", "#000000", "P"),
    ("expB_K216_fanin1", r"$K{=}216$, fan-in 1", "#E69F00", "s"),
    ("expB_K216_fanin2hard", r"$K{=}216$, fan-in 2 (hard)", "#CC79A7", "D"),
    ("expB_K216_fanin3hard", r"$K{=}216$, fan-in 3 (hard)", "#D55E00", "^"),
    ("expB_K216_fanin3", r"$K{=}216$, fan-in 3 (easy)", "#56B4E9", "v"),
]
LEGEND = dict(loc="lower center", bbox_to_anchor=(0.5, 0.94), frameon=True, fancybox=False,
              edgecolor="0.85", facecolor="0.98", framealpha=1.0, columnspacing=1.2,
              handlelength=1.8, handletextpad=0.5, borderaxespad=0.12, borderpad=0.4)


def style(ax):
    ax.set_ylim(-3, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(True, axis="y", linestyle="-", linewidth=0.55, alpha=0.32, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def line(ax, xs, ys, color, marker, markersize=5.0, label=None):
    return ax.plot(xs, ys, label=label, linestyle="-", color=color, marker=marker, markersize=markersize,
                   markeredgewidth=1.0, markerfacecolor="white", markeredgecolor=color, clip_on=False, zorder=3)[0]


def main() -> None:
    rows = list(csv.DictReader(DATA.open()))
    y1 = {(r["config"], r["latex_name"], float(r["epsilon"])): float(r["verified_pct_label_1"]) for r in rows}
    GEN.mkdir(parents=True, exist_ok=True)

    with mpl.rc_context(RC):
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.4, 2.4))
        handles = []
        for name, kw in VARIANTS.items():
            qs = [5, 15]
            handles.append(line(ax0, qs, [y1[(f"expA_Q{q}", name, 0.005)] for q in qs], label=name, **kw))
            ls = [5, 10, 15]
            line(ax1, ls, [y1[(f"expA2_L{l}", name, 0.005)] for l in ls], **kw)
        ax0.set_title("(a) off-path decoy states", pad=4)
        ax1.set_title("(b) required events", pad=4)
        ax0.set_xlabel(r"Number of states $|Q|$"); ax0.set_xticks([5, 10, 15])
        ax1.set_xlabel(r"Chain length $L$"); ax1.set_xticks([5, 10, 15])
        ax0.set_ylabel(r"Certified fraction, $y{=}1$ (%)")
        for ax in (ax0, ax1):
            style(ax)
            ax.margins(x=0.02)
        fig.legend(handles, [h.get_label() for h in handles], ncol=3, **LEGEND)
        fig.subplots_adjust(left=0.07, right=0.99, bottom=0.20, top=0.78, wspace=0.28)
        fig.savefig(GEN / "ablation_automaton.pdf", format="pdf", bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4), sharey=True)
        handles = []
        for k, (ax, name) in enumerate(zip(axes, VARIANTS)):
            for cfg, label, color, marker in ARMS:
                pts = sorted((e, v) for (c, n, e), v in y1.items() if c == cfg and n == name)
                h = line(ax, [p[0] for p in pts], [p[1] for p in pts], color, marker, label=label)
                if k == 0:
                    handles.append(h)
            ax.set_xscale("log")
            ax.set_title(f"({'abc'[k]}) {name}", pad=4)
            ax.set_xlabel(r"Radius $\varepsilon$")
            style(ax)
        axes[0].set_ylabel(r"Certified fraction, $y{=}1$ (%)")
        fig.legend(handles, [h.get_label() for h in handles], ncol=3, **LEGEND)
        fig.subplots_adjust(left=0.07, right=0.99, bottom=0.20, top=0.80, wspace=0.12)
        fig.savefig(GEN / "ablation_alphabet.pdf", format="pdf", bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)

    write_tables(rows)


def read(name):
    return list(csv.DictReader((FD / name).open()))


def cell(r):
    s = f"{float(r['verified_pct_label_0']):.1f}/{float(r['verified_pct_label_1']):.1f}"
    return s + f" (\\textit{{{float(r['time_sec']) / int(r['total']):.1f}}})"


def eps50(pts):
    pts = sorted(pts)
    for (e0, p0), (e1, p1) in zip(pts, pts[1:]):
        if (p0 - 50) * (p1 - 50) <= 0 and p0 != p1:
            s = (50 - p0) / (p1 - p0)
            return math.exp(math.log(e0) + s * (math.log(e1) - math.log(e0)))
    return None


def write_tables(rows) -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    look = {(r["config"], r["latex_name"], float(r["epsilon"])): r for r in rows}

    cols = [("expA_Q5", r"$|Q|{=}5$"), ("expA_Q15", r"$|Q|{=}15$"),
            ("expA2_L5", r"$L{=}5$"), ("expA2_L10", r"$L{=}10$"), ("expA2_L15", r"$L{=}15$")]
    L = [r"\begin{table}[!hb]", r"\centering",
         r"\caption{Automaton-size ablation on NeSyA-MNIST ($K{=}6$, $\varepsilon{=}0.005$, $T{=}20$): certified fraction $y{=}0\,/\,y{=}1$ (\%) by variant, with amortized wall time (\textit{s/seq}). Off-path decoy states grow $|Q|$ with the accepting task fixed; a chain of length $L$ adds $L{-}1$ required events to the accepting path.}",
         r"\label{tab:abl-automaton}", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"\textbf{Variant} & \multicolumn{2}{c}{Decoy states} & \multicolumn{3}{c}{Chain length} \\",
         r"\cmidrule(lr){2-3} \cmidrule(lr){4-6}", " & " + " & ".join(c[1] for c in cols) + r" \\", r"\midrule"]
    for v in VARIANTS:
        L.append(v + " & " + " & ".join(cell(look[(c, v, 0.005)]) for c, _ in cols) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}", ""]
    (TAB / "automaton.tex").write_text(HEADER + "\n".join(L))

    V = "CLG (recursive)"
    widths = {(r["config"], float(r["epsilon"])): float(r["width_p50"]) for r in read("bound_stats.csv")
              if r["variant"] == V and r["label"] == "1"}
    L = [r"\begin{table}[!tp]", r"\centering",
         r"\caption{Alphabet and fan-in ablation ($|Q|{=}4$, $T{=}10$), CLG (recursive) on $y{=}1$ sequences: $\varepsilon_{50}$ is the radius at which half of the sequences certify (log-interpolated), cert.\ \% is the certified fraction at $\varepsilon{=}0.002$, and width is the median bound width at $\varepsilon{=}0.001$. Full results in Table~\ref{tab:abl-alphabet-full}.}",
         r"\label{tab:abl-alphabet}", r"\begin{tabular}{lccc}", r"\toprule",
         r"\textbf{Arm} & $\varepsilon_{50}$ & cert.\ \% at $\varepsilon{=}0.002$ & width at $\varepsilon{=}0.001$ \\", r"\midrule"]
    for cfg, label, _, _ in ARMS:
        pts = [(e, float(r["verified_pct_label_1"])) for (c, n, e), r in look.items() if c == cfg and n == V]
        L.append(f"{label} & {eps50(pts):.4f} & {float(look[(cfg, V, 0.002)]['verified_pct_label_1']):.1f} & {widths[(cfg, 0.001)]:.4f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (TAB / "alphabet.tex").write_text(HEADER + "\n".join(L))

    L = [r"\begin{table}[!tp]", r"\centering",
         r"\caption{Alphabet and fan-in ablation, full results ($|Q|{=}4$, $T{=}10$): certified fraction $y{=}0\,/\,y{=}1$ (\%) by variant, arm, and $\varepsilon$, with amortized wall time (\textit{s/seq}).}",
         r"\label{tab:abl-alphabet-full}", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{llrrr}", r"\toprule",
         r"\textbf{Arm} & $\varepsilon$ & " + " & ".join(VARIANTS) + r" \\", r"\midrule"]
    for i, (cfg, label, _, _) in enumerate(ARMS):
        eps = sorted({e for (c, _, e) in look if c == cfg})
        for j, e in enumerate(eps):
            L.append((label if j == 0 else "") + f" & ${e:g}$ & " + " & ".join(cell(look[(cfg, v, e)]) for v in VARIANTS) + r" \\")
        if i < len(ARMS) - 1:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}", ""]
    (TAB / "alphabet_full.tex").write_text(HEADER + "\n".join(L))

    eps = 0.005
    logit = [float(r["width"]) for r in read("logit_widths.csv") if abs(float(r["epsilon"]) - eps) < 1e-9]
    pairs = [r for r in read("clg_bound_widths_mnist.csv") if abs(float(r["epsilon"]) - eps) < 1e-9]
    bw = [float(r["baseline_width"]) for r in pairs]
    cw = [float(r["clg_width"]) for r in pairs]
    sp = read("sat_path_dominance.csv")
    gap = lambda lab, b: [float(r[f"actual_{b}"]) - float(r[f"predicted_{b}"]) for r in sp if r["label"] == lab]
    y1 = [r for r in sp if r["label"] == "1"]
    zero_b = sum(int(r["n_regime_b_on_sat_path"]) == 0 for r in y1) / len(y1)
    vals = [
        ("CNN logit width (median)", f"{median(logit):.2f}"),
        ("Transition-score width, baseline (median)", f"{median(bw):.2f}"),
        ("Transition-score width, CLG (median)", f"{median(cw):.4f}"),
        ("Transitions where CLG is strictly tighter", f"{100 * sum(c < b for b, c in zip(bw, cw)) / len(bw):.0f}\\%"),
        None,
        ("Temporal gap, $y{=}1$ lower bound (median)", f"{abs(median(gap('1', 'lb'))):.3f}"),
        ("Temporal gap, $y{=}0$ lower bound (median)", f"{abs(median(gap('0', 'lb'))):.3f}"),
        ("Temporal gap, $y{=}0$ upper bound (mean)", f"{mean(gap('0', 'ub')):.2f}"),
        ("$y{=}1$ sequences with no regime-B transition on the SAT-accepting path", f"{100 * zero_b:.1f}\\%"),
    ]
    L = [r"\begin{table}[!tp]", r"\centering",
         r"\caption{Slack decomposition on NeSyA-MNIST at $\varepsilon{=}0.005$ (log-probability units). Transition-score widths are taken over all (frame, transition) pairs; the temporal gap is the actual end-to-end bound minus the bound predicted by summing per-step bounds along the SAT-accepting path.}",
         r"\label{tab:abl-slack}", r"\begin{tabular}{lr}", r"\toprule", r"\textbf{Quantity} & \textbf{Value} \\", r"\midrule"]
    for v in vals:
        L.append(r"\midrule" if v is None else f"{v[0]} & {v[1]} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (TAB / "slack.tex").write_text(HEADER + "\n".join(L))


if __name__ == "__main__":
    main()
