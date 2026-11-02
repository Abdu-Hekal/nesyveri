"""
Shared helpers for the experiment scripts (paths, NeSy variant configs, LaTeX, subprocess).
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Repo root = parent of experiments/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
APPENDIX_TABLES_DIR = TABLES_DIR / "appendix"
FIGURES_DIR = RESULTS_DIR / "figures"
FIG_DATA_DIR = FIGURES_DIR / "data"
FIG_GEN_DIR = FIGURES_DIR / "gen"
MNIST_CONFIG = PROJECT_ROOT / "examples" / "MNIST" / "system.yaml"
# Dim-3 (triplet) MNIST_EXT: six groups × five logits each → joint assignment space at each timestep.
# Test split (only_test: true in system.yaml): 600 balanced sequences. run_mnist_ext_main_eps.py defaults to 100; use 600 for full split.
MNIST_EXT_DIM3_CONFIG = (
    PROJECT_ROOT
    / "examples"
    / "MNIST_EXT"
    / "len_30_dim_3_10_states_3variate"
    / "system.yaml"
)
CAVIAR_CONFIG = PROJECT_ROOT / "examples" / "CAVIAR" / "system.yaml"


def ensure_out_dirs() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    APPENDIX_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_GEN_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class NesyVariant:
    """Maps to nesyveri.py flags for e2e log-space."""

    latex_name: str
    use_logits: bool = True
    path_unroll: bool = False
    temporal_op: bool = False
    trans_simplex: bool = False
    trans_simplex_bidir: bool = False
    state_simplex: bool = False
    use_contrastive_gap: bool = True
    extra_flags: list[str] = field(default_factory=list)
    # LiRPA (None = omit flag; use nesyveri defaults)
    lirpa_method: str | None = None

    def build_cmd(
        self,
        config_path: Path,
        epsilon: float,
        num_sequences: int,
        batch_size: int,
        crown_batch_size: int | None = None,
    ) -> list[str]:
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "nesyveri.py"),
            "--config",
            str(config_path),
            "--epsilon",
            str(epsilon),
            "--method",
            "e2e",
            "--num-sequences",
            str(num_sequences),
            "--batch-size",
            str(batch_size),
            "--experiment-json",
        ]
        if crown_batch_size is not None:
            cmd.extend(["--crown-batch-size", str(crown_batch_size)])
        if self.use_logits:
            cmd.append("--logits")
        if self.path_unroll:
            cmd.append("--path-unroll")
        if self.temporal_op:
            cmd.append("--temporal")
        if self.trans_simplex:
            cmd.append("--trans-simplex")
        if self.trans_simplex_bidir:
            cmd.append("--trans-simplex-bidir")
        if self.state_simplex:
            cmd.append("--state-simplex")
        if not self.use_contrastive_gap:
            cmd.append("--no-clg")
        if self.lirpa_method is not None:
            cmd.extend(["--lirpa-method", self.lirpa_method])
        cmd.extend(self.extra_flags)
        return cmd


def main_variants() -> list[NesyVariant]:
    """The four main variants (baseline, CLG recursive, CLG path-unroll, CLG temporal-op).

    Transition/state interval simplex is off for main runs; the simplex scripts sweep
    ``--trans-simplex`` and ``--state-simplex`` on the CLG temporal-op stack.
    """
    return [
        NesyVariant(
            latex_name="Baseline (recursive)",
            use_logits=True,
            use_contrastive_gap=False,
            trans_simplex=False,
            state_simplex=False,
        ),
        NesyVariant(
            latex_name="CLG (recursive)",
            use_logits=True,
            use_contrastive_gap=True,
            trans_simplex=False,
            state_simplex=False,
        ),
        NesyVariant(
            latex_name="CLG path-unroll",
            use_logits=True,
            path_unroll=True,
            use_contrastive_gap=True,
            trans_simplex=False,
            state_simplex=False,
        ),
        NesyVariant(
            latex_name="CLG temporal-op",
            use_logits=True,
            temporal_op=True,
            use_contrastive_gap=True,
            trans_simplex=False,
            trans_simplex_bidir=False,
            state_simplex=False,
        ),
    ]


def mnist_ext_variants() -> list[NesyVariant]:
    """Variants for MNIST extended main table: same structural comparison as default MNIST minus path-unroll (memory)."""
    return [v for v in main_variants() if v.latex_name != "CLG path-unroll"]


def caviar_variants() -> list[NesyVariant]:
    """Variants for CAVIAR main table.

    Path-unroll is dropped. At the longest CAVIAR sequence (T_ds=43 with
    stride=25) the number of valid automaton paths blows up combinatorially
    and the path-select tensor doesn't fit in memory.  Three variants
    remain: baseline-recursive, CLG-recursive, CLG-temporal-op.
    """
    return [v for v in main_variants() if v.latex_name != "CLG path-unroll"]


def run_nesyveri(
    variant: NesyVariant,
    *,
    config_path: Path,
    epsilon: float,
    num_sequences: int,
    batch_size: int,
    fixed_sequence_length: int | None = None,
    crown_batch_size: int | None = None,
    stream_output: bool = False,
    verbose: bool = False,
    dump_bounds: str | None = None,
) -> dict:
    """Run one verification; return parsed dict (includes verified_pct, time_sec, etc.)."""
    actual_config = config_path
    if fixed_sequence_length is not None:
        if config_path.resolve() != MNIST_CONFIG.resolve():
            raise ValueError(
                "fixed_sequence_length is MNIST-only; use examples/MNIST/system.yaml as config_path."
            )
        from experiments.mnist_fixed_length_config import mnist_config_with_fixed_sequence_length

        actual_config = mnist_config_with_fixed_sequence_length(fixed_sequence_length)

    cmd = variant.build_cmd(
        actual_config,
        epsilon,
        num_sequences,
        batch_size,
        crown_batch_size=crown_batch_size,
    )
    if verbose:
        cmd.append("--verbose")
    if dump_bounds is not None:
        cmd.extend(["--dump-bounds", str(dump_bounds)])
    env = {**os.environ, "NO_COLOR": "1", "PYTHONPATH": str(PROJECT_ROOT)}
    if stream_output:
        proc = subprocess.Popen(
            cmd,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        chunks: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            chunks.append(line)
        rc = int(proc.wait())
        out = "".join(chunks)
    else:
        proc = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        rc = proc.returncode
        out = proc.stdout + proc.stderr
    for line in reversed(out.strip().split("\n")):
        line = line.strip()
        if line.startswith("{"):
            try:
                data = json.loads(line)
                data["success"] = rc == 0
                data["latex_name"] = variant.latex_name
                data.setdefault("error", "" if rc == 0 else "exit_nonzero")
                return data
            except json.JSONDecodeError:
                pass
    return {
        "verified": 0,
        "total": num_sequences,
        "verified_pct": 0.0,
        "time_sec": 0.0,
        "success": False,
        "error": "no_json",
        "latex_name": variant.latex_name,
        "total_label_0": 0,
        "total_label_1": 0,
        "verified_label_0": 0,
        "verified_label_1": 0,
        "verified_pct_label_0": 0.0,
        "verified_pct_label_1": 0.0,
    }


def latex_esc(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def format_time_sec(sec: float) -> str:
    if sec >= 60:
        return f"{sec / 60:.1f}m"
    return f"{sec:.1f}s"


# CSV columns shared by the main MNIST and MNIST-extended ε tables.
# Includes per-label certified counts/fractions so the LaTeX builder can
# stratify by class label (y=0 vs y=1).
EPS_TABLE_FIELDS: list[str] = [
    "latex_name",
    "epsilon",
    "verified",
    "total",
    "verified_pct",
    "verified_label_0",
    "total_label_0",
    "verified_pct_label_0",
    "verified_label_1",
    "total_label_1",
    "verified_pct_label_1",
    "time_sec",
    "success",
    "error",
]


def empty_eps_row(latex_name: str, epsilon: float, total: int) -> dict:
    """Placeholder row for --dry-run with all per-label fields zeroed."""
    return {
        "latex_name": latex_name,
        "epsilon": epsilon,
        "verified": 0,
        "total": total,
        "verified_pct": 0.0,
        "verified_label_0": 0,
        "total_label_0": 0,
        "verified_pct_label_0": 0.0,
        "verified_label_1": 0,
        "total_label_1": 0,
        "verified_pct_label_1": 0.0,
        "time_sec": 0.0,
        "success": True,
        "error": "",
    }


def build_eps_table_latex(
    rows: list[dict],
    epsilons: list[float],
    variant_order: list[str],
    caption: str,
    label: str,
) -> str:
    """Build a per-ε table whose cells show per-label certified fractions and wall time.

    Cell format: ``y0\\% / y1\\% (time)``, y=0 first, y=1 second; caption
    notes the convention. The aggregate certified fraction is recoverable from
    the CSV (``verified_pct``).
    """
    lookup: dict[tuple[str, float], dict] = {}
    for r in rows:
        lookup[(r["latex_name"], float(r["epsilon"]))] = r

    colspec = "l" + "r" * len(epsilons)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\resizebox{\columnwidth}{!}{%",
        f"\\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        r"\textbf{Variant} & "
        + " & ".join(f"$\\varepsilon={e}$" for e in epsilons)
        + r" \\",
        r"\midrule",
    ]
    for name in variant_order:
        cells = [latex_esc(name)]
        for e in epsilons:
            r = lookup.get((name, e), {})
            err = r.get("error")
            if err:
                cells.append(r"\texttt{--}")
                continue
            v0 = r.get("verified_pct_label_0")
            v1 = r.get("verified_pct_label_1")
            t = r.get("time_sec", 0.0)
            if v0 is None or v1 is None:
                v = r.get("verified_pct", 0.0)
                cells.append(f"{v:.1f}\\% ({format_time_sec(t)})")
            else:
                cells.append(
                    f"{float(v0):.1f} / {float(v1):.1f}\\% ({format_time_sec(t)})"
                )
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}", ""])
    return "\n".join(lines)


def build_eps_table_latex_unstratified(
    rows: list[dict],
    epsilons: list[float],
    variant_order: list[str],
    caption: str,
    label: str,
) -> str:
    """Per-ε table with a single certified-count cell per (variant, ε).

    Cell format: ``verified/total (time)``.  Used for benchmarks whose
    sequences don't have a binary {accepting, not} split. Every
    correctly-classified sequence is verified against its own per-sequence
    target accepting state, so there is only one number to report.
    """
    lookup: dict[tuple[str, float], dict] = {}
    for r in rows:
        lookup[(r["latex_name"], float(r["epsilon"]))] = r

    colspec = "l" + "r" * len(epsilons)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\resizebox{\columnwidth}{!}{%",
        f"\\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        r"\textbf{Variant} & "
        + " & ".join(f"$\\varepsilon={e}$" for e in epsilons)
        + r" \\",
        r"\midrule",
    ]
    for name in variant_order:
        cells = [latex_esc(name)]
        for e in epsilons:
            r = lookup.get((name, e), {})
            err = r.get("error")
            if err:
                cells.append(r"\texttt{--}")
                continue
            v = int(r.get("verified", 0))
            n = int(r.get("total", 0))
            t = r.get("time_sec", 0.0)
            cells.append(f"{v}/{n} ({format_time_sec(t)})")
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}", ""])
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


# Colorblind-friendly palette (approx. Okabe--Ito); distinct markers for monochrome prints.
_VARIANT_LINE_KW: dict[str, dict[str, Any]] = {
    "Baseline (recursive)": {
        "color": "#0072B2",
        "marker": "o",
        "markersize": 5.0,
        "markeredgewidth": 1.0,
        "markerfacecolor": "white",
    },
    "CLG (recursive)": {
        "color": "#E69F00",
        "marker": "s",
        "markersize": 5.0,
        "markeredgewidth": 1.0,
        "markerfacecolor": "white",
    },
    "CLG path-unroll": {
        "color": "#009E73",
        "marker": "^",
        "markersize": 6.0,
        "markeredgewidth": 1.0,
        "markerfacecolor": "white",
    },
    "CLG temporal-op": {
        "color": "#CC79A7",
        "marker": "D",
        "markersize": 4.5,
        "markeredgewidth": 1.0,
        "markerfacecolor": "white",
    },
}
_FALLBACK_STYLE_CYCLE: list[dict[str, Any]] = [
    {"color": "#332288", "marker": "o", "markersize": 5.0, "markeredgewidth": 1.0, "markerfacecolor": "white"},
    {"color": "#88CCEE", "marker": "s", "markersize": 5.0, "markeredgewidth": 1.0, "markerfacecolor": "white"},
    {"color": "#44AA99", "marker": "^", "markersize": 6.0, "markeredgewidth": 1.0, "markerfacecolor": "white"},
    {"color": "#DDCC77", "marker": "D", "markersize": 4.5, "markeredgewidth": 1.0, "markerfacecolor": "white"},
]


def try_matplotlib_plot_lines(
    out_pdf: Path,
    series: dict[str, list[tuple[float, float]]],
    *,
    xlabel: str,
    ylabel: str,
    title: str,
    xticks: list[float] | None = None,
    show_legend: bool = True,
) -> bool:
    """Plot multiple named series for publication PDFs (single-column width, serif fonts).

    Each series is a list of (x, y) points. Returns False if matplotlib is not installed.

    If ``xticks`` is set (e.g. integer sequence lengths), those values are used as x-axis ticks.
    """
    try:
        import matplotlib as mpl

        mpl.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import ticker
    except ImportError:
        return False

    # Single-column figure (~3.4 in); legend below axes.
    _pub_rc: dict[str, Any] = {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 9.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "axes.linewidth": 0.9,
        "grid.linewidth": 0.55,
        "lines.linewidth": 1.85,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }

    # Compact width for inclusion at ~0.52 of text width; legend above axes when enabled.
    fig_w, fig_h = 2.85, 2.5
    with mpl.rc_context(_pub_rc):
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=False)

        for i, (name, pts) in enumerate(series.items()):
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            kw = dict(_VARIANT_LINE_KW.get(name, _FALLBACK_STYLE_CYCLE[i % len(_FALLBACK_STYLE_CYCLE)]))
            mfc = kw.pop("markerfacecolor", "white")
            ax.plot(
                xs,
                ys,
                label=name,
                linestyle="-",
                clip_on=False,
                zorder=3,
                markeredgecolor=kw["color"],
                markerfacecolor=mfc,
                **kw,
            )

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title, pad=6)

        ax.set_ylim(bottom=0)
        ax.margins(x=0.02)
        if xticks is not None:
            ax.set_xticks(xticks)
        else:
            ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, min_n_ticks=3))

        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, integer=False))

        ax.grid(True, axis="y", linestyle="-", linewidth=0.55, alpha=0.32, zorder=0)
        ax.set_axisbelow(True)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.9)
        ax.spines["bottom"].set_linewidth(0.9)

        if show_legend:
            ax.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, 1.0),
                ncol=2,
                frameon=True,
                fancybox=False,
                edgecolor="0.85",
                facecolor="0.98",
                framealpha=1.0,
                columnspacing=0.95,
                handlelength=2.0,
                handletextpad=0.5,
                borderaxespad=0.35,
            )
            # Room above axes for centered multi-column legend (title empty in the T-scaling figure).
            fig.subplots_adjust(bottom=0.18, left=0.14, right=0.97, top=0.68)
        else:
            fig.subplots_adjust(bottom=0.18, left=0.14, right=0.97, top=0.96)

        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
    return True


def try_matplotlib_plot_two_panels(
    out_pdf: Path,
    series_left: dict[str, list[tuple[float, float]]],
    series_right: dict[str, list[tuple[float, float]]],
    *,
    xlabel: str,
    ylabel_left: str,
    ylabel_right: str,
    xticks: list[float] | None = None,
) -> bool:
    """Two side-by-side line plots with one figure-level legend centered above both panels."""
    try:
        import matplotlib as mpl

        mpl.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import ticker
    except ImportError:
        return False

    _pub_rc: dict[str, Any] = {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 9.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "axes.linewidth": 0.9,
        "grid.linewidth": 0.55,
        "lines.linewidth": 1.5,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }

    # Match height to the stratified per-transition figure (2.4 in)
    fig_w, fig_h = 7.4, 2.4
    panel_titles = ("(a) certified fraction", "(b) wall time")
    with mpl.rc_context(_pub_rc):
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(fig_w, fig_h), constrained_layout=False)
        handles: list[Any] = []

        for i, (name, pts_l) in enumerate(series_left.items()):
            if not pts_l:
                continue
            kw = dict(_VARIANT_LINE_KW.get(name, _FALLBACK_STYLE_CYCLE[i % len(_FALLBACK_STYLE_CYCLE)]))
            mfc = kw.pop("markerfacecolor", "white")
            edge = kw["color"]
            xs_l = [p[0] for p in pts_l]
            ys_l = [p[1] for p in pts_l]
            (h0,) = ax0.plot(
                xs_l,
                ys_l,
                label=name,
                linestyle="-",
                clip_on=False,
                zorder=3,
                markeredgecolor=edge,
                markerfacecolor=mfc,
                **kw,
            )
            handles.append(h0)

            pts_r = series_right.get(name, [])
            if pts_r:
                xs_r = [p[0] for p in pts_r]
                ys_r = [p[1] for p in pts_r]
                ax1.plot(
                    xs_r,
                    ys_r,
                    linestyle="-",
                    clip_on=False,
                    zorder=3,
                    markeredgecolor=edge,
                    markerfacecolor=mfc,
                    **kw,
                )

        for k, ax in enumerate((ax0, ax1)):
            ax.set_xlabel(xlabel)
            ax.set_title(panel_titles[k], pad=4)
            ax.set_ylim(bottom=0)
            ax.margins(x=0.02)
            if xticks is not None:
                ax.set_xticks(xticks)
            else:
                ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, min_n_ticks=3))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, integer=False))
            ax.grid(True, axis="y", linestyle="-", linewidth=0.55, alpha=0.32, zorder=0)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_linewidth(0.9)
            ax.spines["bottom"].set_linewidth(0.9)

        ax0.set_ylabel(ylabel_left)
        ax1.set_ylabel(ylabel_right)

        labels = [h.get_label() for h in handles]
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.94),
            ncol=4,
            frameon=True,
            fancybox=False,
            edgecolor="0.85",
            facecolor="0.98",
            framealpha=1.0,
            columnspacing=1.2,
            handlelength=1.8,
            handletextpad=0.5,
            borderaxespad=0.12,
            borderpad=0.4,
        )

        # Tight layout: leave room above for the legend, narrow side margins.
        fig.subplots_adjust(left=0.07, right=0.99, bottom=0.20, top=0.78, wspace=0.28)

        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
    return True
