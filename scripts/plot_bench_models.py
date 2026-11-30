"""Draw the figures and tables of the 8-model bench.

Inputs: every finished run (a directory with ``eval/``) under
``experiments/runs/`` named ``ppe_6class_<model>_scratch_*``. One run
gives ``metrics.csv`` (per-epoch validation), ``eval/pt_fp32_ppe6_test
.json`` (FP32 PyTorch, PC), ``eval/rknn_int8_ppe6_test.json`` (INT8 on
the board NPU, replayed on the PC, protocol v2), ``complexity.json``,
``bench/tier1_int8_CORE_0_1_2*.json`` (eval_perf latency, one file per
session) with ``*_layers.json`` (per-layer table) and
``bench/tier2_int8_CORE_0_1_2.json`` (RKNNLite on the board, the
``post`` field is the CPU post-processing time per image).

``DIR/report/`` holds the figures in the order of the write-up, the
tables and the captions. At most four panels per image, tagged (a),
(b), ... under each plot.

* report 01: validation mAP50-95 against epoch, one line per model;
  (a) epochs 1 to 200, (b) epochs 150 to 200 enlarged.
* report 02: (a) parameters, (b) GFLOPs, (c) test AP50-95, FP32 next to
  INT8, (d) FP32 test AP50-95 of each class (heat map).
* report 03: (a) NPU latency (eval_perf) with the CPU post-processing
  time stacked on it, (b) share of the layer time by operator placement
  (NPU on several cores, NPU on one core, NPU without workload, CPU).
* Table T: the numbers of all figures (tables.md and table_T.tex).

A bar is the mean over seeds; the NPU latency of a model is the median
of its eval_perf sessions (3 seeds x 3 sessions). No error bars: the
standard deviations are in Table T.

The look follows ``deploy/tools/plot/plot_bench_infer.py``: serif text,
full frame with inward ticks, no title (captions go to
``captions.md``), PNG 300 dpi.

Usage: python -m scripts.plot_bench_models --out DIR
"""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from ai.paths import RUNS_DIR

BLACK = "#000000"
GRID = "#d0d0d0"
FP32_FILE = "pt_fp32_ppe6_test.json"
INT8_FILE = "rknn_int8_ppe6_test.json"
CORE = "CORE_0_1_2"
# Fixed order and style per model, so a model keeps its look in every
# figure: (run model name, label, colour, marker, linestyle, hollow).
# Size of the (a), (b) captions: 41 px at 300 dpi, as in the deploy
# figures (axis labels are 9 pt).
CAPTION_PT = 9.84
MODELS = [
    ("yolov5n_scratch", "YOLOv5n", "#0072B2", "o", "-", False),
    ("yolov6n_scratch", "YOLOv6n", "#D55E00", "s", "--", True),
    ("yolov8n_scratch", "YOLOv8n", "#009E73", "^", "-", False),
    ("yolov9t_scratch", "YOLOv9t", "#E69F00", "v", "--", False),
    ("yolov10n_scratch", "YOLOv10n", "#CC79A7", "D", ":", True),
    ("yolo11n_scratch", "YOLO11n", "#56B4E9", "P", "-", False),
    ("yolo12n_scratch", "YOLO12n", "#999999", "X", "--", True),
    ("yolo26n_scratch", "YOLO26n", "#000000", "*", ":", False),
]
CLASSES = ["Helmet", "NoHelmet", "NoVest", "Vest", "RegularHat", "Person"]
MAP_COLUMN = "metrics/mAP50-95(B)"
# Operator placement classes (key, label, colour, hatch).
PLACEMENTS = [
    ("split", "NPU, split over cores", "#0072B2", ""),
    ("single", "NPU, one core", "#E69F00", "///"),
    ("none", "NPU, no workload", "#999999", "..."),
    ("cpu", "CPU", "#D55E00", "xxx"),
]


def style_axes(ax: plt.Axes) -> None:
    """Give an axes the paper look."""
    for side in ax.spines.values():
        side.set_color(BLACK)
        side.set_linewidth(0.8)
    ax.tick_params(direction="in", top=True, right=True, labelsize=8)
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def placement(layer: dict) -> str:
    """Return the placement class of one row of the layer table."""
    if layer["target"] == "CPU":
        return "cpu"
    shares = [
        float(x.rstrip("%")) for x in (layer["workload"] or "0/0/0").split("/")
    ]
    if max(shares) == 0:
        return "none"
    return "single" if max(shares) >= 99.9 else "split"


def read_json(path: Path) -> dict | None:
    """Return a JSON file, or None when it does not exist."""
    return json.loads(path.read_text()) if path.exists() else None


def finished_runs() -> dict[str, list[dict]]:
    """Return, per run model name, the data of every finished run."""
    runs: dict[str, list[dict]] = defaultdict(list)
    for run in sorted(RUNS_DIR.glob("ppe_6class_*_scratch_*")):
        eval_path = run / "eval" / FP32_FILE
        if not eval_path.exists():
            continue
        with (run / "metrics.csv").open() as fh:
            rows = [
                {k.strip(): v for k, v in row.items()}
                for row in csv.DictReader(fh)
            ]
        bench = run / "bench"
        sessions = [
            json.loads(p.read_text())["npu_latency_ms"]
            for p in sorted(bench.glob(f"tier1_int8_{CORE}*.json"))
            if not p.name.endswith("_layers.json")
        ]
        layers = read_json(bench / f"tier1_int8_{CORE}_layers.json")
        post = read_json(bench / f"tier2_int8_{CORE}.json")
        name = run.name.removeprefix("ppe_6class_").split("_200ep")[0]
        runs[name].append(
            {
                "run": run.name,
                "val_map": [float(r[MAP_COLUMN]) for r in rows],
                "test": json.loads(eval_path.read_text()),
                "int8": read_json(run / "eval" / INT8_FILE),
                "complexity": read_json(run / "complexity.json"),
                "latency": sessions,
                "layers": layers["layers"] if layers else None,
                "cpu_ops": sorted(
                    read_json(bench / f"tier1_int8_{CORE}.json")["cpu_ops"]
                )
                if sessions
                else [],
                "post_ms": post["latency_ms"]["post"]["p50"] if post else None,
            }
        )
    return runs


def mean_std(values: list[float]) -> tuple[float, float]:
    """Return mean and standard deviation (0 for one value)."""
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return statistics.fmean(values), std


def complexity_of(runs: dict, name: str) -> dict | None:
    """Return the complexity of a model (same for every seed)."""
    return next((r["complexity"] for r in runs[name] if r["complexity"]), None)


def latency_of(runs: dict, name: str) -> list[float]:
    """Return every eval_perf session median of a model, all seeds."""
    return [v for r in runs[name] for v in r["latency"]]


def post_of(runs: dict, name: str) -> float:
    """Return the mean over seeds of the median CPU post time (ms)."""
    return statistics.fmean(
        r["post_ms"] for r in runs[name] if r["post_ms"] is not None
    )


def centre_captions(
    fig: plt.Figure, pairs: list[tuple[plt.Axes, plt.Artist]]
) -> None:
    """Centre each caption under the frame of its axes.

    The captions of one row of panels share the lowest height the
    layout gave any of them, so a row reads as one line.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    placed = []
    for ax, art in pairs:
        box = art.get_window_extent(renderer)
        art.set_visible(False)
        frame = ax.get_window_extent(renderer)
        row = ax.get_subplotspec().rowspan.start
        placed.append(
            (art, row, (frame.x0 + frame.x1) / 2, (box.y0 + box.y1) / 2)
        )
    lowest: dict[int, float] = {}
    for _, row, _, y in placed:
        lowest[row] = min(y, lowest.get(row, y))
    inv = fig.transFigure.inverted()
    for art, row, x, _ in placed:
        fx, fy = inv.transform((x, lowest[row]))
        fig.text(
            fx,
            fy,
            art.get_text(),
            fontsize=CAPTION_PT,
            ha="center",
            va="center_baseline",
        )


def convergence_figure(runs: dict, path: Path) -> None:
    """Draw validation mAP50-95 against epoch, two panels in one file.

    (a) epochs 1 to 200, (b) epochs 150 to 200 enlarged. A line is the
    mean over seeds.
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    panels = (
        (axes[0], "(a) Epochs 1 to 200", (0, 200), (0.45, 0.70)),
        (axes[1], "(b) Epochs 150 to 200, enlarged", (150, 200), (0.65, 0.67)),
    )
    for name, label, color, _, line, _ in MODELS:
        if name not in runs:
            continue
        curves = [r["val_map"] for r in runs[name]]
        epochs = list(range(1, min(len(c) for c in curves) + 1))
        mean = [
            statistics.fmean(c[i] for c in curves) for i in range(len(epochs))
        ]
        for ax, *_ in panels:
            ax.plot(
                epochs,
                mean,
                color=color,
                linestyle=line,
                linewidth=1.1,
                label=label,
            )
    tags = []
    for ax, tag, xlim, ylim in panels:
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Epoch", fontsize=9)
        ax.set_ylabel("Validation mAP50-95", fontsize=9)
        tags.append(
            (
                ax,
                ax.text(
                    0.5,
                    -0.251,
                    tag,
                    transform=ax.transAxes,
                    fontsize=CAPTION_PT,
                    ha="center",
                    va="top",
                ),
            )
        )
        style_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=8,
        fontsize=7.5,
        frameon=False,
        columnspacing=1.0,
        handlelength=2.0,
    )
    fig.subplots_adjust(
        left=0.075, right=0.975, top=0.97, bottom=0.351, wspace=0.27
    )
    centre_captions(fig, tags)
    fig.savefig(path, dpi=300)
    plt.close(fig)


Pair = tuple[float, float] | None
# One colour per quantity (Okabe-Ito, safe for colour-blind readers),
# the same in every figure: FP32 AP blue, INT8 AP vermilion, NPU
# latency green, parameters sky blue, GFLOPs reddish purple.
BLUE, ORANGE, SKY, GREEN, PURPLE, GRAY = (
    "#0072B2",
    "#D55E00",
    "#56B4E9",
    "#009E73",
    "#CC79A7",
    "#999999",
)


@dataclass(frozen=True)
class Panel:
    """One vertical-bar chart: a value per model, no error bars."""

    label: str  # vertical axis label
    caption: str  # text after the tag, e.g. "Parameters"
    fmt: str  # format of the number printed above a bar
    color: str
    value: Callable[[dict, str], Pair]
    stack: Callable[[dict, str], float] | None = None  # second segment
    legend: tuple[str, str] | None = None  # names of bar and stack


def latency_xy(runs: dict, name: str) -> Pair:
    """Return the NPU latency: median and std of the sessions."""
    values = latency_of(runs, name)
    if not values:
        return None
    return statistics.median(values), statistics.pstdev(values)


def latency_post_xy(runs: dict, name: str) -> Pair:
    """Return NPU latency plus the CPU post-processing median."""
    base = latency_xy(runs, name)
    if base is None:
        return None
    return base[0] + post_of(runs, name), base[1]


def cost_x(key: str) -> Callable[[dict, str], Pair]:
    """Return an x-extractor for a model cost of complexity.json."""

    def get(runs: dict, name: str) -> Pair:
        cx = complexity_of(runs, name)
        return (cx[key], 0.0) if cx else None

    return get


def bar_panel(
    ax: plt.Axes, runs: dict, panel: Panel, tag: str | None = None
) -> None:
    """Draw the bars of a panel, one per model; value printed on top."""
    names = [m for m in MODELS if m[0] in runs]
    x = list(range(len(names)))
    base = [panel.value(runs, m[0])[0] for m in names]
    ax.bar(x, base, 0.62, color=panel.color, edgecolor=BLACK, linewidth=0.5)
    top = list(base)
    if panel.stack:
        extra = [panel.stack(runs, m[0]) for m in names]
        ax.bar(
            x,
            extra,
            0.62,
            bottom=base,
            color=GRAY,
            edgecolor=BLACK,
            linewidth=0.5,
            hatch="///",
        )
        top = [a + b for a, b in zip(base, extra, strict=True)]
    for xi, t in zip(x, top, strict=True):
        ax.text(
            xi,
            t + max(top) * 0.012,
            format(t, panel.fmt),
            ha="center",
            va="bottom",
            fontsize=7,
        )
    ax.set_ylim(0, max(top) * (1.32 if panel.legend else 1.14))
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [m[1] for m in names], rotation=40, ha="right", fontsize=8
    )
    ax.set_ylabel(panel.label, fontsize=9)
    if tag:
        ax.set_xlabel(tag, fontsize=CAPTION_PT, labelpad=6)
    style_axes(ax)
    ax.grid(axis="x", visible=False)
    if panel.legend:
        ax.legend(
            handles=[
                Patch(
                    facecolor=panel.color,
                    edgecolor=BLACK,
                    label=panel.legend[0],
                ),
                Patch(
                    facecolor=GRAY,
                    edgecolor=BLACK,
                    hatch="///",
                    label=panel.legend[1],
                ),
            ],
            loc="upper left",
            fontsize=7.5,
            frameon=True,
            edgecolor=BLACK,
            fancybox=False,
            ncol=2,
            columnspacing=0.8,
            handletextpad=0.4,
        )


def grid_figure(
    runs: dict,
    items: list[tuple[Panel | Callable[[plt.Axes, dict], None], str]],
    path: Path,
) -> None:
    """Draw one image of panels, two per row, tagged (a), (b), ....

    An item is a bar Panel or a function drawing on an axes, with the
    text of its caption.
    """
    ncols = 2
    nrows = -(-len(items) // ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.5 * ncols, 3.4 * nrows), squeeze=False
    )
    tags = []
    for i, (ax, (kind, text)) in enumerate(zip(axes.flat, items, strict=True)):
        tag = f"({'abcdef'[i]}) {text}"
        if isinstance(kind, Panel):
            bar_panel(ax, runs, kind, tag)
            tags.append((ax, ax.xaxis.label))
            continue
        kind(ax, runs)
        if ax.get_xlabel():  # the axis already has its own x label
            art = ax.text(
                0.5,
                -0.26,
                tag,
                transform=ax.transAxes,
                fontsize=CAPTION_PT,
                ha="center",
                va="top",
            )
        else:
            ax.set_xlabel(tag, fontsize=CAPTION_PT, labelpad=6)
            art = ax.xaxis.label
        tags.append((ax, art))
    fig.tight_layout()
    centre_captions(fig, tags)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fp32_int8_panel(ax: plt.Axes, runs: dict) -> None:
    """Draw FP32 and INT8 test AP50-95 side by side per model."""
    shown = [m for m in MODELS if m[0] in runs]
    width = 0.38
    for offset, key, label, color, hatch in (
        (-width / 2, "test", "FP32 (PC)", "#0072B2", ""),
        (width / 2, "int8", "INT8 (NPU)", "#D55E00", "///"),
    ):
        stats = [
            mean_std([r[key]["map50_95"] for r in runs[m[0]] if r[key]])
            for m in shown
        ]
        ax.bar(
            [k + offset for k in range(len(shown))],
            [s[0] for s in stats],
            width,
            color=color,
            edgecolor=BLACK,
            linewidth=0.6,
            hatch=hatch,
            label=label,
        )
        for k, (value, _) in enumerate(stats):
            ax.text(
                k + offset,
                value + 0.012,
                f"{value:.3f}",
                rotation=90,
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
    ax.set_xticks(range(len(shown)))
    ax.set_xticklabels(
        [m[1] for m in shown], rotation=40, ha="right", fontsize=8
    )
    ax.set_xlim(-0.6, len(shown) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Test AP50-95", fontsize=9)
    ax.legend(
        loc="upper center",
        fontsize=8,
        frameon=True,
        edgecolor=BLACK,
        ncol=2,
    )
    style_axes(ax)


def per_class_panel(ax: plt.Axes, runs: dict) -> None:
    """Draw FP32 test AP50-95 of each class and model as a heat map."""
    shown = [m for m in MODELS if m[0] in runs]
    grid = [
        [
            statistics.fmean(
                r["test"]["per_class"][c]["ap50_95"] for r in runs[m[0]]
            )
            for c in CLASSES
        ]
        for m in shown
    ]
    low = min(min(row) for row in grid)
    high = max(max(row) for row in grid)
    ax.imshow(
        grid, cmap="Blues", vmin=low - 0.03, vmax=high + 0.01, aspect="auto"
    )
    for i, row in enumerate(grid):
        for j, value in enumerate(row):
            ax.text(
                j,
                i,
                f"{value:.3f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value > (low + high) / 2 else BLACK,
            )
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, fontsize=8, rotation=30, ha="right")
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels([m[1] for m in shown], fontsize=8)
    ax.tick_params(direction="in", length=0)
    for side in ax.spines.values():
        side.set_color(BLACK)
        side.set_linewidth(0.8)


def placement_shares(runs: dict, name: str) -> dict[str, float]:
    """Return the percent of layer time per placement (mean, seeds)."""
    per_seed = []
    for r in runs[name]:
        if not r["layers"]:
            continue
        time = {key: 0.0 for key, *_ in PLACEMENTS}
        for layer in r["layers"]:
            time[placement(layer)] += layer["time_us"] or 0
        total = sum(time.values())
        per_seed.append({k: 100 * v / total for k, v in time.items()})
    return {
        key: statistics.fmean(s[key] for s in per_seed)
        for key, *_ in PLACEMENTS
    }


def placement_panel(ax: plt.Axes, runs: dict) -> None:
    """Draw the layer-time share by operator placement."""
    shown = [m for m in MODELS if m[0] in runs]
    shares = [placement_shares(runs, m[0]) for m in shown]
    left = [0.0] * len(shown)
    for key, label, color, hatch in PLACEMENTS:
        values = [s[key] for s in shares]
        ax.barh(
            range(len(shown)),
            values,
            left=left,
            height=0.7,
            color=color,
            edgecolor=BLACK,
            linewidth=0.5,
            hatch=hatch,
            label=label,
        )
        left = [a + b for a, b in zip(left, values, strict=True)]
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels([m[1] for m in shown], fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_ylim(len(shown) - 0.4, -0.6)
    ax.set_xlabel("Share of layer time (%)", fontsize=9)
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        fontsize=7.5,
        frameon=False,
        ncol=2,
        columnspacing=0.8,
        handletextpad=0.4,
    )


def cell(values: list[float], digits: int = 4) -> str:
    """Format mean, with +/- std when there is more than one value."""
    mean, std = mean_std(values)
    if len(values) > 1:
        return f"{mean:.{digits}f} +/- {std:.{digits}f}"
    return f"{mean:.{digits}f}"


def table_rows(runs: dict) -> list[list[str]]:
    """Return the cells of table T, one row per model."""
    rows = []
    for name, label, *_ in MODELS:
        if name not in runs:
            continue
        cx = complexity_of(runs, name) or {}
        lat = latency_of(runs, name)
        post = post_of(runs, name)
        ops = sorted({o for r in runs[name] for o in r["cpu_ops"]})
        rows.append(
            [
                label,
                str(len(runs[name])),
                f"{cx.get('params_m', float('nan')):.2f}",
                f"{cx.get('gflops', float('nan')):.2f}",
                cell([r["test"]["map50_95"] for r in runs[name]]),
                cell([r["int8"]["map50_95"] for r in runs[name]]),
                cell([r["int8"]["map50"] for r in runs[name]]),
                f"{statistics.median(lat):.1f} "
                f"({min(lat):.1f} to {max(lat):.1f})",
                f"{post:.2f}",
                ", ".join(ops) if ops else "none",
            ]
        )
    return rows


TABLE_HEAD = [
    "Model",
    "Seeds",
    "Params (M)",
    "GFLOPs",
    "AP50-95 FP32",
    "AP50-95 INT8",
    "AP50 INT8",
    "NPU latency (ms)",
    "CPU post (ms)",
    "CPU ops in graph",
]


def tables(runs: dict) -> str:
    """Return the markdown tables."""
    rows = table_rows(runs)
    lines = [
        "# Tables of the 8-model bench",
        "",
        "Table T. FP32 and INT8 accuracy, cost and latency of the 8 models.",
        "",
        "| " + " | ".join(TABLE_HEAD) + " |",
        "|" + "---|" * len(TABLE_HEAD),
    ]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    for title, key in (
        ("AP50-95 per class, FP32 (test)", "test"),
        ("AP50-95 per class, INT8 (test)", "int8"),
    ):
        lines += [
            "",
            title + ":",
            "",
            "| Model | " + " | ".join(CLASSES) + " |",
            "|---|" + "---|" * len(CLASSES),
        ]
        for name, label, *_ in MODELS:
            if name not in runs:
                continue
            lines.append(
                f"| {label} | "
                + " | ".join(
                    cell(
                        [r[key]["per_class"][c]["ap50_95"] for r in runs[name]]
                    )
                    for c in CLASSES
                )
                + " |"
            )
    lines += [
        "",
        "Layer time share by operator placement (percent, mean over seeds):",
        "",
        "| Model | " + " | ".join(p[1] for p in PLACEMENTS) + " |",
        "|---|" + "---|" * len(PLACEMENTS),
    ]
    for name, label, *_ in MODELS:
        if name in runs:
            share = placement_shares(runs, name)
            lines.append(
                f"| {label} | "
                + " | ".join(f"{share[p[0]]:.1f}" for p in PLACEMENTS)
                + " |"
            )
    lines.append("")
    return "\n".join(lines)


def latex_table(runs: dict) -> str:
    """Return table T as a booktabs LaTeX table."""
    cols = [0, 2, 3, 4, 5, 7, 8]
    head = [TABLE_HEAD[i] for i in cols]
    body = [
        " & ".join(r[i].replace("+/-", "$\\pm$") for i in cols) + " \\\\"
        for r in table_rows(runs)
    ]
    return "\n".join(
        [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Accuracy, cost and latency of the eight detectors.}",
            "\\label{tab:bench}",
            "\\begin{tabular}{l" + "r" * (len(cols) - 1) + "}",
            "\\toprule",
            " & ".join(head) + " \\\\",
            "\\midrule",
            *body,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )


def captions(runs: dict) -> str:
    """Return the figure and table captions (numbers of report/)."""
    seeds = sorted({len(v) for v in runs.values()})
    note = (
        "Models are trained from random weights on ppe_6class (2800 train "
        "images) at 640x640 for 200 epochs with the Ultralytics defaults "
        f"(AdamW), seeds per model: {seeds}."
    )
    bars = (
        "A bar is the mean over seeds, starts at zero and carries its "
        "value; the standard deviations are in Table T."
    )
    int8 = (
        "INT8 is one stock Ultralytics RKNN w8a8 recipe with 300 "
        "calibration images, run on the board NPU, with NMS and metrics "
        "on the PC."
    )
    lat = (
        "NPU latency is the eval_perf graph time (RK3588, core mask "
        "0+1+2, frequencies locked, decode inside the graph, no "
        "preprocessing and no NMS): median of 5 calls per session, "
        "3 sessions per run, bar at the median of all runs of the model."
    )
    post = (
        "CPU post-processing is the median time per test image of the "
        "deployed postprocess (confidence 0.25, IoU 0.7) on the board CPU."
    )
    return "\n".join(
        [
            "# Captions of the 8-model bench (numbers of report/)",
            "",
            "**Figure 1.** Validation mAP50-95 against epoch (valid "
            "split, 350 images). A line is the mean over seeds. (a) Epochs "
            "1 to 200, vertical axis from 0.45. (b) Epochs 150 to 200, "
            "vertical range 0.650 to 0.670. The drop after epoch 190 is "
            "where the Ultralytics setting close_mosaic (10) turns mosaic "
            f"augmentation off for the last 10 epochs. {note}",
            "",
            "**Figure 2.** Fused model at 640x640 and its accuracy on the "
            "test split (350 images, protocol v2): (a) parameters, in "
            "millions; (b) GFLOPs; (c) AP50-95, FP32 (PyTorch, PC) next to "
            f"INT8 (board NPU). {int8} (d) FP32 AP50-95 of each "
            f"class. {bars} {note}",
            "",
            f"**Figure 3.** (a) {lat} The hatched segment is the CPU "
            f"post-processing added on top. {post} (b) Share of the layer "
            "time of the INT8 model by placement of the operator "
            "(eval_perf per-layer table, perf_debug session, mean over "
            "seeds): NPU with the work split over several cores, NPU on one "
            "core, NPU operator with no workload entry, and CPU. The shares "
            "are of the summed layer times of the debug session, which "
            f"differs from the latency in (a). {bars} {note}",
            "",
            "**Table T.** Parameters and GFLOPs (fused model, 640x640); "
            "FP32 AP50-95 (PyTorch) and INT8 AP50-95 and AP50 (board NPU) "
            "on the test split, mean +/- standard deviation over seeds; "
            "NPU latency as in Figure 3(a), median with the range of all runs "
            f"and sessions; CPU post-processing as in Figure 3(a). {note}",
            "",
        ]
    )


def main() -> int:
    """Draw the figures, return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["STIXGeneral"]
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["hatch.linewidth"] = 0.4
    runs = finished_runs()
    out = args.out
    report = out / "report"
    report.mkdir(parents=True, exist_ok=True)
    latency = Panel(
        "NPU + CPU post-processing (ms)",
        "NPU latency and CPU post-processing",
        ".1f",
        GREEN,
        latency_xy,
        stack=post_of,
        legend=("NPU", "CPU post"),
    )
    gflops = Panel(
        "GFLOPs (640x640)",
        "GFLOPs at 640x640",
        ".2f",
        PURPLE,
        cost_x("gflops"),
    )
    params = Panel(
        "Parameters (M)", "Parameters", ".2f", SKY, cost_x("params_m")
    )
    grid_figure(
        runs,
        [
            (params, "Parameters"),
            (gflops, "GFLOPs at 640x640"),
            (fp32_int8_panel, "FP32 against INT8 AP50-95"),
            (per_class_panel, "FP32 AP50-95 per class"),
        ],
        report / "02_cost_accuracy.png",
    )
    grid_figure(
        runs,
        [
            (latency, "NPU latency and CPU post-processing"),
            (placement_panel, "Layer time by operator placement"),
        ],
        report / "03_npu_latency.png",
    )
    convergence_figure(runs, report / "01_convergence.png")
    out = report
    (out / "tables.md").write_text(tables(runs), encoding="utf-8")
    (out / "table_T.tex").write_text(latex_table(runs), encoding="utf-8")
    (out / "captions.md").write_text(captions(runs), encoding="utf-8")
    print(f"models: {sorted(runs)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
