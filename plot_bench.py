"""Plot the benchmark sweeps: offline (preprocessing) vs online, time and communication.

Reads runtime/bench/{coords_*,clients_*,servers_*}.json (written by run_partB.py
--bench-out) and saves PNGs to runtime/bench/plots/:
  coords.png, clients.png, servers.png  - one figure per sweep: time | communication
  breakdown_<run>.png                    - per-stage time and communication of one run
  summary_table.png                      - all runs in one table

Usage:  python plot_bench.py [--dir runtime/bench] [--breakdown clients_n6]
"""
import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OFFLINE, ONLINE = "#257de0", "#f47230"        # validated categorical pair (blue, orange)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SWEEPS = [("coords", "d", "Number of coordinates d (model parameters)"),
          ("clients", "clients", "Number of clients n"),
          ("servers", "servers", "Number of servers K")]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlecolor": TEXT,
    "axes.titleweight": "bold", "legend.frameon": False, "axes.axisbelow": True,
})


def load(dirpath, prefix):
    runs = []
    for f in sorted(glob.glob(str(Path(dirpath) / f"{prefix}_*.json"))):
        b = json.load(open(f))
        runs.append((Path(f).stem, b))
    return runs


def _line(ax, xs, ys, color, marker, label):
    ax.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=8,
            markeredgecolor="white", markeredgewidth=2, label=label, zorder=3)
    ax.annotate(label, (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", color=TEXT, fontsize=9)


def plot_sweep(dirpath, outdir, prefix, key, xlabel):
    runs = load(dirpath, prefix)
    if not runs:
        print(f"no runtime files for sweep '{prefix}', skipped")
        return
    pts = sorted((r[1]["meta"][key], r[1]["overall"]["totals"]) for r in runs)
    xs = [p[0] for p in pts]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, field, scale, ylabel, title in (
            (axes[0], "seconds", 1, "Time (s)", "Computation time"),
            (axes[1], "bytes", 1e-6, "Data sent (MB)", "Communication")):
        _line(ax, xs, [p[1]["offline"][field] * scale for p in pts], OFFLINE, "o", "Offline (preprocessing)")
        _line(ax, xs, [p[1]["online"][field] * scale for p in pts], ONLINE, "s", "Online")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        ax.set_xticks(xs)
        ax.set_ylim(bottom=0)
        ax.margins(x=0.18)
    meta = runs[0][1]["meta"]
    fixed = {"d": f"n={meta['clients']}, K={meta['servers']}",
             "clients": f"d={meta['d']}, K={meta['servers']}",
             "servers": f"n={meta['clients']}, d={meta['d']}"}[key]
    fig.suptitle(f"Offline vs online cost as {xlabel.split(' (')[0].lower()} grows  ({fixed}, "
                 f"MPC: {meta.get('mpc_protocol', meta.get('mpc'))}, 1 round)", color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    out = outdir / f"{prefix}.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("saved", out)


def plot_breakdown(dirpath, outdir, run):
    f = Path(dirpath) / f"{run}.json"
    if not f.exists():
        print(f"{f} not found, breakdown skipped")
        return
    rows = [r for r in json.load(open(f))["overall"]["rows"] if r["phase"] != "setup"]
    rows.sort(key=lambda r: (r["phase"] != "offline", r["stage"]))
    labels = [r["stage"] for r in rows]
    colors = [OFFLINE if r["phase"] == "offline" else ONLINE for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.45 * len(rows) + 1.6), sharey=True)
    for ax, field, scale, xlabel in ((axes[0], "seconds", 1, "Time (s)"),
                                     (axes[1], "bytes", 1e-6, "Data sent (MB)")):
        vals = [r[field] * scale for r in rows]
        ax.barh(range(len(rows)), vals, color=colors, height=0.7, edgecolor="white", linewidth=2)
        for i, v in enumerate(vals):
            ax.annotate(f"{v:.1f}", (v, i), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT2)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.15)
    axes[0].set_yticks(range(len(rows)), labels)
    axes[0].invert_yaxis()
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=OFFLINE, label="Offline (preprocessing)"),
                            Patch(color=ONLINE, label="Online")], loc="lower right")
    fig.suptitle(f"Cost per stage: {run}", color=TEXT, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    out = outdir / f"breakdown_{run}.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("saved", out)


def plot_table(dirpath, outdir):
    files = sorted(glob.glob(str(Path(dirpath) / "*.json")))
    if not files:
        return
    hdr = ["run", "n", "K", "d", "pairs", "offline s", "offline MB", "online s", "online MB"]
    cells = []
    for f in files:
        b = json.load(open(f))
        m, t = b["meta"], b["overall"]["totals"]
        cells.append([Path(f).stem, m["clients"], m["servers"], m["d"], m["pairs"],
                      f"{t['offline']['seconds']:.1f}", f"{t['offline']['bytes'] / 1e6:.1f}",
                      f"{t['online']['seconds']:.1f}", f"{t['online']['bytes'] / 1e6:.1f}"])
    fig, ax = plt.subplots(figsize=(11, 0.35 * len(cells) + 0.9))
    ax.axis("off")
    tab = ax.table(cellText=cells, colLabels=hdr, loc="center", cellLoc="right", colLoc="right")
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    for (r, _), cell in tab.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(weight="bold", color=TEXT)
    fig.tight_layout()
    out = outdir / "summary_table.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runtime/bench")
    ap.add_argument("--breakdown", default="clients_n6",
                    help="run (file name without .json) to show stage by stage")
    args = ap.parse_args()
    outdir = Path(args.dir) / "plots"
    outdir.mkdir(parents=True, exist_ok=True)
    for prefix, key, xlabel in SWEEPS:
        plot_sweep(args.dir, outdir, prefix, key, xlabel)
    plot_breakdown(args.dir, outdir, args.breakdown)
    plot_table(args.dir, outdir)


if __name__ == "__main__":
    main()
