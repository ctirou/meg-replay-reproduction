"""Manuscript figure: source-level reproduction of Buch et al. 2021, Figure 2B-C.

Three one-column strips (89 mm wide), saved as separate files to be stacked. Left (as Figure 2B):
forward replays of 41324 per second against replay duration, the 16 durations evenly
spaced. Right (as Figure 2C): rates at 50 ms.
  1. reproduction: pre- and post-training rest beamformed whole, inter-practice rest in
     10-s blocks, as in the original pipeline;
  2. every rest beamformed in 10-s blocks;
  3. decoders trained on shuffled keypress labels (dummy classifiers), applied to the
     rests of panel 1. Right: cross-validated accuracy of the true and the dummy decoders.

Left: mean across participants (PCHIP through the 16 durations) with its 95% CI
(mean +/- 1.96 SEM). Bar on top: durations where inter-practice rest differs from
pre-training rest (paired t-test, BH-FDR across the 16 durations; the other comparisons
are in stats.txt). Right: one dot per
participant (grey lines join each participant's values), violin, mean (line) and its
95% CI (box); paired t-tests against inter-practice rest (*** p < .001, ** p < .01,
* p < .05, n.s. otherwise; exact values in stats.txt). Panel 3, right: balanced
cross-validated accuracy of the four-keypress decoders, one dot per participant, dashed
line at chance (25%); paired t-test true vs shuffled labels, and the shuffled-label
accuracy against chance (one-sample t-test) in stats.txt.

    python figure_source_buch.py        # -> BUCH_DERIV/source/figures/source_signed/manuscript/
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.interpolate import PchipInterpolator
from scipy.stats import ttest_1samp, ttest_rel

import base_buch as base

VARIANT = "source_signed"
WIDTH, HEIGHT = 3.5, 1.2      # inches per strip: one column (89 mm); three strips 3.6 in
B_BOX = (0.28, 0.33, 1.98, 0.75)          # axes (left, bottom, width, height), inches
C_BOX = (2.68, 0.33, 0.78, 0.75)
I50 = base.TSCLS.index(2)                 # 50 ms
DUR = base.DURATIONS.astype(int)

STYLE = {
    "pre":   dict(color="#5aa9e6", marker="s", label="Pre-training rest", short="Pre"),
    "inter": dict(color="#3b3bb3", marker="o", label="Inter-practice rest", short="Inter"),
    "post":  dict(color="#b44fd6", marker="^", label="Post-training rest", short="Post"),
    "pre10": dict(color="#e53e3e", marker="D", label="Pre-training rest (10-s blocks)",
                  short="Pre 10-s"),
}
INK, MUTED = "0.15", "0.45"
ACC_STYLE = {"true": dict(color="0.35", label="True\nlabels"),
             "shuffled": dict(color="#e8871e", label="Shuffled\nlabels")}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial"],
    "font.size": 5, "axes.labelsize": 6, "axes.linewidth": .4, "axes.edgecolor": INK,
    "xtick.major.width": .4, "ytick.major.width": .4, "xtick.major.size": 1.8,
    "ytick.major.size": 1.8, "xtick.labelsize": 5, "ytick.labelsize": 5,
    "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK,
    "pdf.fonttype": 42, "svg.fonttype": "none",
})


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def load():
    """Forward (41324) rates, (n_participants, 16 durations), by condition; None when a
    condition has not been computed for every participant."""
    subjects, D = base.load_group(VARIANT)
    C = [np.load(base.RESULTS / VARIANT / s / "controls.npz") for s in subjects]

    def get(files, key):
        have = sum(key in f.files for f in files)
        if have < len(files):
            print(f"{key}: {have}/{len(files)} participants, left out (source_level_buch.py)")
            return None
        return np.stack([f[key][0] for f in files])

    true = {k: get(D, f"{k}_rates") for k in ("pre", "inter", "post")}
    true10 = {"pre": get(C, "pre10_rates"), "inter": true["inter"], "post": get(C, "post10_rates")}
    shuf = {k: get(C, f"shuffled_{k}_rates") for k in ("pre", "inter", "post")}

    def balanced(c):
        return np.mean(np.diag(c) / c.sum(1))
    acc = {"true": np.array([balanced(d["cv_confusion"]) for d in D]),
           "shuffled": np.array([balanced(c["shuffled_confusion"]) for c in C])}
    return {
        "panel1_reproduction": ("Source-level reproduction", true),
        "panel2_10s_beamformers": ("Every rest beamformed in 10-s blocks", true10),
        "panel3_dummy_classifiers": ("Dummy classifiers (shuffled labels)", shuf),
    }, acc


def pstr(p):
    return "p < .001" if p < .001 else f"p = {p:.3f}".replace("0.", ".", 1)


def stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."


def comparisons(series):
    """(other condition, its rates, paired t, p at 50 ms, FDR mask over durations)
    for inter-practice rest against every other condition."""
    inter = series["inter"]
    out = []
    for k, arr in series.items():
        if k == "inter":
            continue
        p = np.array([ttest_rel(inter[:, t], arr[:, t])[1] for t in range(len(DUR))])
        t50, p50 = ttest_rel(inter[:, I50], arr[:, I50])
        out.append((k, arr, t50, p50, base.bh_reject(np.nan_to_num(p, nan=1.0))))
    return out


# --------------------------------------------------------------------------------------
# Panels
# --------------------------------------------------------------------------------------
def axes_at(fig, box):
    l, b, w, h = box
    ax = fig.add_axes([l / WIDTH, b / HEIGHT, w / WIDTH, h / HEIGHT])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ax


def curves(ax, series, sig, ymax, row_step, legend):
    """Figure 2B: smoothed means, 95% CI bands, and on top the durations where
    inter-practice differs from pre-training rest (sig, FDR mask). legend: the conditions
    listed in the legend (the strips share their colours, so each is listed once)."""
    x = np.arange(len(DUR))
    xf = np.linspace(0, x[-1], 400)
    for xi in x:
        ax.axvline(xi, color="0.9", lw=.3, zorder=0)
    handles = []
    for k, arr in series.items():
        st = STYLE[k]
        m, ci = arr.mean(0), 1.96 * arr.std(0, ddof=1) / np.sqrt(len(arr))
        ax.fill_between(xf, np.maximum(PchipInterpolator(x, m - ci)(xf), 0),
                        PchipInterpolator(x, m + ci)(xf), color=st["color"], alpha=.18, lw=0,
                        zorder=1)
        ax.plot(xf, PchipInterpolator(x, m)(xf), color=st["color"], lw=.6, zorder=3)
        ax.plot(x, m, st["marker"], color=st["color"], mec="k", mew=.2, ms=2, ls="none",
                zorder=4)
        if k in legend:
            handles.append(Line2D([], [], color=st["color"], marker=st["marker"], mec="k",
                                  mew=.2, ms=2, lw=.6, label=st["label"]))
    y = ymax * (1 - row_step * .6)
    for xi in x[sig]:
        ax.plot([xi - .5, xi + .5], [y, y], color=STYLE["pre"]["color"], lw=.5,
                solid_capstyle="butt", zorder=5)
    ax.set_xlim(-.5, x[-1] + .5)
    ax.set_ylim(0, ymax)
    ax.set_xticks(x, [str(d) for d in DUR], rotation=90)
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.set_yticks(np.arange(0, ymax * (1 - row_step * 1.3), 1))
    ax.set_xlabel("Replay duration (ms)", fontstyle="italic", labelpad=1)
    ax.set_ylabel("Replays per second", fontstyle="italic", labelpad=1.5)
    if handles:
        ax.legend(handles=handles, loc="upper right",
                  bbox_to_anchor=(1, 1 - row_step * 1.4), frameon=False,
                  fontsize=4.5, handlelength=1.6, handletextpad=.4, borderaxespad=0,
                  labelspacing=.25)


def dots(ax, series, comps, ymax):
    """Figure 2C at 50 ms: participants, violins, mean and 95% CI, paired t-tests."""
    keys = list(series)
    V = np.column_stack([series[k][:, I50] for k in keys])
    pos = np.arange(len(keys))
    for row in V:
        ax.plot(pos, row, color="0.82", lw=.15, zorder=1)
    for i, k in enumerate(keys):
        c, v = STYLE[k]["color"], V[:, i]
        body = ax.violinplot(v, [i], widths=.75, showextrema=False)["bodies"][0]
        body.get_paths()[0].vertices[:, 1] = np.maximum(body.get_paths()[0].vertices[:, 1], 0)
        body.set(facecolor=c, alpha=.16, edgecolor="none", zorder=0)
        m, ci = v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v))
        ax.add_patch(Rectangle((i - .2, m - ci), .4, 2 * ci, facecolor=c, alpha=.35,
                               edgecolor=c, lw=.3, zorder=3))
        ax.plot([i - .3, i + .3], [m, m], color=c, lw=.8, zorder=4, solid_capstyle="butt")
        ax.scatter(np.full(len(v), i), v, s=1, color=c, alpha=.75, lw=0, zorder=2,
                   clip_on=False)
    j = keys.index("inter")
    h, gap = .025 * ymax, .06
    for k, _, _, p, _ in comps:
        a, b = sorted((j, keys.index(k)))
        level = 0 if b - a == 1 else b - a - 1
        y = V.max() + ymax * (.04 + .12 * level)
        a, b = a + gap, b - gap
        s = stars(p)
        ax.plot([a, a, b, b], [y - h, y, y, y - h], color=INK, lw=.35)
        ax.text((a + b) / 2, y + h * (-.6 if s[0] == "*" else .4), s, ha="center",
                va="bottom", fontsize=6 if s[0] == "*" else 4.5)
    ax.set_xlim(-.55, len(keys) - .45)
    ax.set_ylim(0, ymax)
    ax.set_yticks(np.arange(0, ymax + 1e-9, 1 if ymax <= 5 else 2))
    ax.set_xticks(pos, [STYLE[k]["short"].replace(" ", "\n") for k in keys])
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.set_ylabel("Replays per second", fontstyle="italic", labelpad=1.5)


def dots_ymax(series, comps):
    """Smallest y limit (to 0.1) that holds every participant and the brackets (placed
    as in dots(), about 7% of the limit for the stars or n.s. above a bracket)."""
    keys = list(series)
    vmax = max(series[k][:, I50].max() for k in keys)
    j = keys.index("inter")
    top = max(abs(keys.index(k) - j) for k, *_ in comps) - 1     # highest bracket level
    return np.ceil(10 * vmax / (1 - .04 - .12 * top - .07)) / 10


def accuracy(ax, acc):
    """Panel 3, right: balanced CV accuracy (%) of the true and the shuffled-label
    decoders, one dot per participant (grey lines join them), mean and 95% CI."""
    keys = list(acc)
    A = 100 * np.column_stack([acc[k] for k in keys])
    for row in A:
        ax.plot([0, 1], row, color="0.82", lw=.15, zorder=1)
    for i, k in enumerate(keys):
        c, v = ACC_STYLE[k]["color"], A[:, i]
        m, ci = v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v))
        ax.add_patch(Rectangle((i - .2, m - ci), .4, 2 * ci, facecolor=c, alpha=.35,
                               edgecolor=c, lw=.3, zorder=3))
        ax.plot([i - .3, i + .3], [m, m], color=c, lw=.8, zorder=4, solid_capstyle="butt")
        ax.scatter(np.full(len(v), i), v, s=1, color=c, alpha=.75, lw=0, zorder=2)
    ax.axhline(25, color=MUTED, lw=.4, ls=(0, (3, 2)), zorder=0)
    ax.text(-.5, 26, "Chance", fontsize=4.5, color=MUTED, ha="left", va="bottom")
    ymax = 90
    y, h = A.max() + .04 * ymax, .025 * ymax
    ax.plot([.06, .06, .94, .94], [y - h, y, y, y - h], color=INK, lw=.35)
    ax.text(.5, y - .6 * h, stars(ttest_rel(A[:, 0], A[:, 1])[1]), ha="center",
            va="bottom", fontsize=6)
    ax.set_xlim(-.55, 1.55)
    ax.set_ylim(0, ymax)
    ax.set_yticks([0, 25, 50, 75])
    ax.set_xticks([0, 1], [ACC_STYLE[k]["label"] for k in keys])
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.set_ylabel("Decoding accuracy (%)", fontstyle="italic", labelpad=1.5)


# --------------------------------------------------------------------------------------
def main():
    loaded, acc = load()
    panels = {name: (title, {k: v for k, v in series.items() if v is not None})
              for name, (title, series) in loaded.items()}
    comps = {name: comparisons(series) for name, (_, series) in panels.items()}
    # common y scales, so that the stacked strips compare directly: one for the curves,
    # and for the 50-ms plots one per set of conditions (panels 1-2 share theirs)
    row_step = .08
    top_ci = max((a.mean(0) + 1.96 * a.std(0, ddof=1) / np.sqrt(len(a))).max()
                 for _, s in panels.values() for a in s.values())
    ymax_b = np.ceil(10 * top_ci / (1 - row_step * 1.3)) / 10
    violins = [n for n in panels if not n.startswith("panel3")]   # panel 3: accuracy
    need = {n: dots_ymax(panels[n][1], comps[n]) for n in violins}
    ymax_c = {n: max(need[o] for o in violins if list(panels[o][1]) == list(panels[n][1]))
              for n in violins}

    out = base.fig_dir(VARIANT) / "manuscript"
    out.mkdir(exist_ok=True)
    report, listed = [], set()
    for name, (title, series) in panels.items():
        fig = plt.figure(figsize=(WIDTH, HEIGHT))
        ax_b, ax_c = axes_at(fig, B_BOX), axes_at(fig, C_BOX)
        sig_pre = next(sig for k, _, _, _, sig in comps[name] if k == "pre")
        curves(ax_b, series, sig_pre, ymax_b, row_step, set(series))
        listed |= set(series)
        if name in violins:
            dots(ax_c, series, comps[name], ymax_c[name])
        else:
            accuracy(ax_c, acc)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(out / f"{name}.{ext}", dpi=600)
        plt.close(fig)

        n = len(next(iter(series.values())))
        report.append(f"{name}: {title} (n = {n})")
        if name not in violins:
            t, s_ = 100 * acc["true"], 100 * acc["shuffled"]
            tt, pt = ttest_rel(t, s_)
            t1, p1 = ttest_1samp(s_, 25)
            report.append(f"  balanced CV accuracy: true labels {t.mean():.1f} ± "
                          f"{t.std(ddof=1) / np.sqrt(n):.1f}% (range {t.min():.1f}-{t.max():.1f}), "
                          f"shuffled labels {s_.mean():.1f} ± {s_.std(ddof=1) / np.sqrt(n):.1f}% "
                          f"(range {s_.min():.1f}-{s_.max():.1f}); true vs shuffled "
                          f"t({n - 1}) = {tt:.2f}, {pstr(pt)}; shuffled vs chance (25%) "
                          f"t({n - 1}) = {t1:.2f}, {pstr(p1)}")
        for k, arr in series.items():
            v = arr[:, I50]
            report.append(f"  {STYLE[k]['label']:34s} 50 ms {v.mean():.2f} ± "
                          f"{v.std(ddof=1) / np.sqrt(n):.2f} (mean ± SEM)")
        for k, _, t, p, sig in comps[name]:
            report.append(f"  inter vs {k:6s} 50 ms t({n - 1}) = {t:.2f}, {pstr(p)}; FDR-"
                          f"significant at {', '.join(map(str, DUR[sig])) or 'no'} ms")
    (out / "stats.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
