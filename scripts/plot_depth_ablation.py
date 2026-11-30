"""Charts for docs/ablacja_glebi.md: does depth help, and can depth be predicted from RGB?

Reads runs/{abl_rgb,abl_depth_real,abl_depth_pred}/ (log.csv, results.json),
runs/depth_from_rgb/results.json and the height caches; writes PNGs to docs/img/ablacja_glebi/.

    python scripts/plot_depth_ablation.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nutrition5k.config import CACHE_DIR, RUNS_DIR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img" / "ablacja_glebi"
CACHE = "384x512"

# reference palette (dataviz skill), light mode; first 3 categorical slots validate all-pairs
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
RUNS = [  # (run dir, label, color) - color follows the variant in every chart
    ("abl_rgb", "tylko RGB", "#2a78d6"),
    ("abl_depth_real", "RGB + prawdziwa głębia", "#eb6834"),
    ("abl_depth_pred", "RGB + głębia z RGB", "#1baf7a"),
]
TARGETS = [("kcal", "kalorie"), ("mass", "masa"), ("fat", "tłuszcz"), ("carb", "węglowodany"),
           ("protein", "białko")]
BLUE = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#86b6ef", "#2a78d6", "#104281", "#0d366b"])
ORANGE = LinearSegmentedColormap.from_list("orange", ["#fdf6f2", "#f4b08f", "#eb6834", "#9c3a12"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
})


def load_runs():
    res, curves = {}, {}
    for name, _, _ in RUNS:
        res[name] = json.loads((RUNS_DIR / name / "results.json").read_text(encoding="utf-8"))
        with open(RUNS_DIR / name / "log.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        curves[name] = (np.array([int(r["epoch"]) for r in rows]),
                        np.array([float(r["val_mean_pct"]) for r in rows]))
    return res, curves


def fig_test_bars(res):
    groups = [lbl for _, lbl in TARGETS] + ["średnio (5)"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    w, gap = 0.27, 0.02
    x = np.arange(len(groups))
    for i, (name, label, color) in enumerate(RUNS):
        vals = [res[name]["test"][k]["pct"] for k, _ in TARGETS] + [res[name]["test_mean_pct"]]
        xs = x + (i - 1) * (w + gap)
        ax.bar(xs, vals, w, color=color, label=label, zorder=3)
        # values only on the summary group (full numbers are in the doc's table)
        ax.text(xs[-1], vals[-1] + 0.4, f"{vals[-1]:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x, groups)
    ax.set_ylabel("% MAE na teście (mniej = lepiej)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 27)
    ax.set_title("Błąd na zbiorze testowym (507 dań)")
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.0))
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(OUT / "test_mae.png", dpi=160)
    plt.close(fig)


def fig_val_curves(curves):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for name, label, color in RUNS:
        ep, val = curves[name]
        ax.plot(ep, val, color=color, lw=2, label=label, zorder=3)
    ax.set_ylim(13.5, 22)
    ax.set_xlim(0, 39)
    ax.set_xlabel("epoka")
    ax.set_ylabel("% MAE na walidacji (średnia 5 celów)")
    ax.set_title("Przebieg treningu (walidacja, 259 dań)")
    ax.legend(loc="upper right")
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(OUT / "val_curves.png", dpi=160)
    plt.close(fig)


def dish_volumes(h, idx):
    """Sum of heights over valid pixels (proportional to food volume)."""
    out = np.empty(len(idx))
    for j, i in enumerate(idx):
        a = np.asarray(h[i], np.float32)
        out[j] = np.nan_to_num(a).clip(0).sum()
    return out


def fig_volume_scatter(real, pred, split):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, s, title in ((axes[0], 2, "test (507 dań)"), (axes[1], 0, "trening, out-of-fold (2723 dania)")):
        idx = np.where(split == s)[0]
        vr = dish_volumes(real, idx) / 1e3
        valid = [np.isfinite(np.asarray(real[i], np.float32)) for i in idx]
        vp = np.array([(np.asarray(pred[i], np.float32) * v).clip(0).sum() for i, v in zip(idx, valid)]) / 1e3
        r = np.corrcoef(vr, vp)[0, 1]
        lo, hi = 60, max(vr.max(), vp.max()) * 1.5
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--", zorder=2)
        bad = vr > 4 * np.maximum(vp, 1e-6)  # sensor says >4x more food than RGB model sees
        ax.scatter(vp[~bad], vr[~bad], s=10, color=RUNS[0][2], alpha=0.55, lw=0, zorder=3)
        if bad.any():
            ax.scatter(vp[bad], vr[bad], s=36, facecolor="none", edgecolor=RUNS[1][2], lw=1.5, zorder=4)
            k = np.argmax(vr * bad)
            ax.annotate(f"{bad.sum()} dania z wadliwą głębią\nz sensora (objętość ~10x)",
                        (vp[k], vr[k]), xytext=(0.6, 0.985), textcoords="axes fraction",
                        fontsize=9, color=INK, va="top",
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("objętość z głębi przewidzianej z RGB")
        ax.set_ylabel("objętość z głębi sensora")
        ax.set_title(title)
        ax.text(0.04, 0.96, f"korelacja r = {r:.2f}", transform=ax.transAxes, va="top", fontsize=10)
        ax.tick_params(length=0, which="both")
    fig.suptitle("Objętość jedzenia: model z RGB vs sensor (suma wysokości, j. umowne, skala log)",
                 x=0.01, ha="left", fontsize=11, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "volume_scatter.png", dpi=160)
    plt.close(fig)


def fig_examples(rgb, real, pred, split, ids):
    """Test dishes at the 10th / 50th / 90th percentile of per-dish height error."""
    idx = np.where(split == 2)[0]
    err = np.empty(len(idx))
    for j, i in enumerate(idx):
        a = np.asarray(real[i], np.float32)
        v = np.isfinite(a)
        err[j] = np.abs(np.asarray(pred[i], np.float32) - np.nan_to_num(a))[v].mean()
    order = np.argsort(err)
    picks = [(idx[order[int(q * (len(idx) - 1))]], err[order[int(q * (len(idx) - 1))]], lbl)
             for q, lbl in ((0.1, "łatwe"), (0.5, "typowe"), (0.9, "trudne"))]

    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(3, 7, width_ratios=[1, 1, 1, 0.045, 0.22, 1, 0.045], wspace=0.08, hspace=0.12)
    axes = [[fig.add_subplot(gs[r, c]) for c in (0, 1, 2, 5)] for r in range(3)]
    for r, (row, (i, e, lbl)) in enumerate(zip(axes, picks)):
        a = np.asarray(real[i], np.float32)
        p = np.asarray(pred[i], np.float32)
        vmax = max(np.nanpercentile(a, 99.5), 2.0)
        row[0].imshow(np.asarray(rgb[i]))
        row[1].imshow(np.ma.masked_invalid(a), cmap=BLUE, vmin=0, vmax=vmax)
        im = row[2].imshow(p, cmap=BLUE, vmin=0, vmax=vmax)
        ie = row[3].imshow(np.ma.masked_invalid(np.abs(p - a)), cmap=ORANGE, vmin=0, vmax=3)
        row[0].set_ylabel(f"{lbl}\nbłąd {e:.2f} cm", rotation=0, ha="right", va="center", fontsize=10, color=INK)
        fig.colorbar(im, cax=fig.add_subplot(gs[r, 3])).set_label("cm nad stołem", color=INK2)
        fig.colorbar(ie, cax=fig.add_subplot(gs[r, 6])).set_label("|błąd| cm", color=INK2)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
    for ax, t in zip(axes[0], ("zdjęcie RGB", "głębia z sensora", "głębia przewidziana z RGB", "błąd")):
        ax.set_title(t, loc="center", fontsize=11)
    fig.suptitle("Przykłady z testu (10. / 50. / 90. percentyl błędu wysokości)", x=0.01, ha="left",
                 fontsize=11, color=INK2)
    fig.savefig(OUT / "depth_examples.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return [str(ids[i]) for i, _, _ in picks]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res, curves = load_runs()
    fig_test_bars(res)
    fig_val_curves(curves)

    meta = np.load(CACHE_DIR / "meta.npz")
    split, ids = meta["split"], meta["dish_ids"]
    rgb = np.load(CACHE_DIR / f"rgb_{CACHE}.npy", mmap_mode="r")
    real = np.load(CACHE_DIR / f"height_{CACHE}.npy", mmap_mode="r")
    pred = np.load(CACHE_DIR / f"height_pred_{CACHE}.npy", mmap_mode="r")
    fig_volume_scatter(real, pred, split)
    shown = fig_examples(rgb, real, pred, split, ids)

    # numbers for the doc's tables
    for name, label, _ in RUNS:
        t = res[name]["test"]
        macro = np.mean([t[k]["pct"] for k in ("fat", "carb", "protein")])
        print(f"{name:>15}: test {res[name]['test_mean_pct']:.2f}  makro {macro:.2f}  "
              + "  ".join(f"{k} {t[k]['pct']:.1f}" for k, _ in TARGETS)
              + f"  | val {res[name]['val_mean_pct']:.2f}")
    print("examples:", shown)
    print("saved ->", OUT)


if __name__ == "__main__":
    main()
