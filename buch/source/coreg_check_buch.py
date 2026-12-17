"""Check figures for the MEG-MRI coregistration (source_level_buch.py --stage coreg).

Per participant (BUCH_DERIV/source/figures/coreg/sub-XX.png):
  - head, cortex and MEG sensors (device -> head transform rebuilt from the .res4 files,
    as in the analysis): front, left, top;
  - the original MRI on planes through each coil: BrainSight coil (+; for CLICKED_COREG,
    the coil placed from clicked landmarks) and MEG coil after the fit (o); both should
    sit on the skin, on the same spot;
  - the registration of the original MRI on the released T1: checkerboard of the two;
    edges should run on across the squares.
Summary (BUCH_DERIV/source/figures/coreg/summary.pdf and summary.tsv): coil-to-scalp distances,
MEG-to-BrainSight coil distances after the fit, scalp-to-sensor distance, and how far the
cortex moves from earlier transforms, if any (BUCH_DERIV/source/results/coreg_clicked_landmarks).
Needs pyvista (pip install -e ".[coreg]").

    python coreg_check_buch.py --all
    python coreg_check_buch.py --subject 05
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import nibabel as nib
import numpy as np
import pyvista
from joblib import Parallel, delayed
from matplotlib.backends.backend_pdf import PdfPages
from mne.transforms import apply_trans
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

import base_buch as base
import source_level_buch as slb
from source_level_buch import COILS, Scalp, head_frame

pyvista.OFF_SCREEN = True
SD = base.SUBJECTS_DIR
FIG = base.FIGURES / "coreg"
OLD = base.RESULTS / "coreg_clicked_landmarks"     # transforms before the original MRIs
COIL_COLOURS = ("#d62728", "#2ca02c", "#1f77b4")


class Frames:
    """Original MRI (scanner RAS) and released T1 (orig.mgz) sampled in surface RAS (mm)."""
    def __init__(self, subject):
        self.orig = nib.load(SD / f"sub-{subject}" / "mri" / "orig.mgz")
        self.mri = nib.load(slb.original_t1(subject))
        self.scanner_to_tkr = slb.original_to_mri(subject)
        self.tkr_to_orig_vox = np.linalg.inv(self.orig.header.get_vox2ras_tkr())
        self.tkr_to_mri_vox = np.linalg.inv(self.mri.affine) @ np.linalg.inv(self.scanner_to_tkr)
        self._data = {}

    def sample(self, which, pts):
        """Intensities of 'orig' (released T1) or 'mri' (original MRI) at tkr points (mm)."""
        img, M = ((self.orig, self.tkr_to_orig_vox) if which == "orig"
                  else (self.mri, self.tkr_to_mri_vox))
        if which not in self._data:
            self._data[which] = np.asanyarray(img.dataobj, dtype=np.float32)
        vox = apply_trans(M, pts.reshape(-1, 3)).T
        return map_coordinates(self._data[which], vox, order=1, cval=0).reshape(pts.shape[:-1])


def plane(centre, normal_axis, half=55, step=.5):
    """Grid of tkr points (mm) on the plane through centre normal to axis 0 (x), 1 (y) or 2 (z);
    rows go up (superior, or anterior for axial), columns go right (anterior or right)."""
    u = np.arange(-half, half + step, step)
    cols, rows = {0: (1, 2), 1: (0, 2), 2: (0, 1)}[normal_axis]
    P = np.zeros((u.size, u.size, 3)) + centre
    P[..., cols] += u[None, :]
    P[..., rows] += u[::-1, None]
    return P, (cols, rows)


# --------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------
def check(subject):
    frames, scalp = Frames(subject), Scalp(subject)
    trans = mne.read_trans(slb.coregister(subject))
    if subject in slb.CLICKED_COREG:
        coils, note = slb.clicked_coils(subject, scalp), "coils from clicked landmarks (CLICKED_COREG)"
    else:
        coils, note = slb.brainsight_coils(subject)
    bs = coils * 1e3                                               # mm, surface RAS
    _, tri = head_frame(subject, "training")                       # m, head
    meg_in_mri = apply_trans(np.linalg.inv(trans["trans"]), tri) * 1e3
    M = slb.original_to_mri(subject)
    R = M[:3, :3] / np.cbrt(np.linalg.det(M[:3, :3]))
    row = dict(subject=subject, note=note,
               reg_rotation_deg=np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec())))
    for k, d in zip(COILS, scalp.distance(coils) * 1e3):
        row[f"{k}_to_scalp_mm"] = d
    for k, d in zip(COILS, np.linalg.norm(meg_in_mri - bs, axis=1)):
        row[f"{k}_fit_residual_mm"] = d
    row["triangle_sides_coils_mm"] = triangle(bs)
    row["triangle_sides_meg_mm"] = triangle(tri * 1e3)
    row.update(brain_shift(subject, trans))
    row.update(sensor_gap(subject, trans, scalp))
    figure(subject, frames, trans, bs, meg_in_mri, row)
    return row


def triangle(p):
    return " ".join(f"{np.linalg.norm(p[i] - p[j]):.1f}" for i, j in ((0, 1), (0, 2), (1, 2)))


def brain_shift(subject, trans):
    """How far the cortex (white surface vertices) moves in the head frame between the
    earlier transform (clicked landmarks) and this one (mm)."""
    old = OLD / f"sub-{subject}-trans.fif"
    if not old.exists():
        return {}
    rr = np.vstack([mne.read_surface(SD / f"sub-{subject}" / "surf" / f"{h}.white")[0]
                    for h in ("lh", "rh")]) / 1e3
    d = np.linalg.norm(apply_trans(trans, rr) - apply_trans(mne.read_trans(old), rr), axis=1) * 1e3
    return {"brain_shift_mean_mm": d.mean(), "brain_shift_max_mm": d.max()}


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def meg_info(subject):
    """Info with the device -> head transform rebuilt from the .res4 files (the raw files
    have none: no .hc), as the analysis does (source_level_buch.raw_with_head)."""
    info = base.read_raw(subject, "training", preload=False).info
    with info._unlock():
        info["dev_head_t"] = head_frame(subject, "training")[0]
    return info


def sensor_gap(subject, trans, scalp):
    """Distance (mm) from the scalp to the nearest MEG sensor, and how many of the 272
    sensors lie inside the scalp (should be 0)."""
    info = meg_info(subject)
    picks = mne.pick_types(info, meg=True, ref_meg=False)
    dev_mri = np.linalg.inv(trans["trans"]) @ info["dev_head_t"]["trans"]
    pos = apply_trans(dev_mri, np.array([info["chs"][i]["loc"][:3] for i in picks]))
    skin = mne.read_surface(SD / f"sub-{subject}" / "bem" / "outer_skin.surf", return_dict=True)[2]
    skin["rr"] = skin["rr"] / 1e3
    inside = mne.surface._CheckInside(mne.surface.complete_surface_info(skin))(pos)
    d = np.abs(scalp.distance(pos)) * 1e3        # unsigned: the sign flips near mesh edges
    return {"scalp_to_sensor_min_mm": d.min(), "sensors_inside_scalp": int(inside.sum())}


def helmet_views(subject, trans, bs, meg_in_mri):
    info = meg_info(subject)
    fig = mne.viz.plot_alignment(info, trans=trans, subject=f"sub-{subject}",
                                 subjects_dir=SD, surfaces={"head": .55, "pial": 1.},
                                 meg=["sensors"], dig=False, coord_frame="mri",
                                 show_axes=False, verbose=False)
    for pts, size in ((bs, 16), (meg_in_mri, 10)):
        for p, c in zip(pts / 1e3, COIL_COLOURS):
            fig.plotter.add_mesh(pyvista.Sphere(radius=size / 2e3 * .6, center=p), color=c)
    shots = []
    centre = np.vstack([bs, meg_in_mri]).mean(0) / 1e3 * [1, 1, 0]
    for az, el in ((90, 90), (180, 90), (0, 0)):          # front, left, top
        mne.viz.set_3d_view(fig, azimuth=az, elevation=el, distance=.55, focalpoint=centre)
        shots.append(fig.plotter.screenshot())
    mne.viz.close_3d_figure(fig)
    return shots


def figure(subject, frames, trans, bs, meg_in_mri, row):
    FIG.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(12, 12.4))
    gs = fig.add_gridspec(3, 3, hspace=.28, wspace=.08)

    for i, (img, name) in enumerate(zip(helmet_views(subject, trans, bs, meg_in_mri),
                                        ("front", "left", "top"))):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(img)
        ax.set_title(f"head, cortex and MEG sensors: {name}", fontsize=9)
        ax.axis("off")

    # original MRI through each coil: nasion sagittal, ears coronal
    names = ("NAC, sagittal", "LEC, coronal", "REC, coronal")
    for i, (name, normal) in enumerate(zip(names, (0, 1, 1))):
        ax = fig.add_subplot(gs[1, i])
        P, (cols, rows) = plane(bs[i], normal, half=45)
        img = frames.sample("mri", P)
        ax.imshow(img, cmap="gray", vmax=np.percentile(img, 99.5),
                  extent=(P[0, 0, cols] - .25, P[0, -1, cols] + .25,
                          P[-1, 0, rows] - .25, P[0, 0, rows] + .25))
        ax.plot(bs[i, cols], bs[i, rows], "+", color=COIL_COLOURS[i], ms=16, mew=2)
        ax.plot(meg_in_mri[i, cols], meg_in_mri[i, rows], "o", mfc="none",
                color=COIL_COLOURS[i], ms=11, mew=1.5)
        off = meg_in_mri[i, normal] - bs[i, normal]
        ax.set_title(f"{name}: coil to scalp {row[COILS[i] + '_to_scalp_mm']:+.1f} mm\n"
                     f"MEG coil {row[COILS[i] + '_fit_residual_mm']:.1f} mm away "
                     f"({off:+.1f} out of plane)", fontsize=8.5)
        ax.set_xticks([]), ax.set_yticks([])
        if normal == 1 and i == 1:
            ax.invert_xaxis()                       # left coil: viewed from the left side

    # registration check: checkerboard released T1 / registered original MRI
    for i, (normal, name) in enumerate(((1, "coronal"), (2, "axial"), (0, "sagittal"))):
        ax = fig.add_subplot(gs[2, i])
        P, (cols, rows) = plane(np.zeros(3), normal, half=100, step=.7)
        a, b = frames.sample("orig", P), frames.sample("mri", P)
        a, b = a / np.percentile(a, 99), b / np.percentile(b[b > 0], 99) if (b > 0).any() else b
        sq = (np.add.outer(np.arange(P.shape[0]), np.arange(P.shape[1])) * 0 +
              ((np.arange(P.shape[0])[:, None] // 23 + np.arange(P.shape[1])[None] // 23) % 2))
        ax.imshow(np.where(sq == 0, a, b), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"registration, {name}: released T1 / original MRI", fontsize=8.5)
        ax.set_xticks([]), ax.set_yticks([])

    shift = (f"; cortex moves {row['brain_shift_mean_mm']:.1f} mm on average "
             f"(max {row['brain_shift_max_mm']:.1f}) from the clicked-landmark coregistration"
             if "brain_shift_mean_mm" in row else "")
    flag = (f"; nearest sensor {row['scalp_to_sensor_min_mm']:.0f} mm from the scalp"
            + (f"\n{row['note']}" if row["note"] else ""))
    what = "clicked landmarks" if subject in slb.CLICKED_COREG else "the BrainSight coils (sidecar)"
    fig.suptitle(f"sub-{subject}: coregistration from {what} (+) and the original MRI; "
                 f"o = MEG coils after the fit\n"
                 f"original MRI -> released T1: {row['reg_rotation_deg']:.1f} deg{shift}{flag}",
                 fontsize=10.5, y=.955 + .012 * bool(row["note"]))
    fig.savefig(FIG / f"sub-{subject}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def summary(rows):
    import pandas as pd
    df = pd.DataFrame(rows).sort_values("subject")
    df.to_csv(FIG / "summary.tsv", sep="\t", index=False, float_format="%.2f")
    x = np.arange(len(df))
    with PdfPages(FIG / "summary.pdf") as pdf:
        fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
        for ax, key, ylabel in ((axes[0], "to_scalp_mm", "BrainSight coil to scalp (mm)"),
                                (axes[1], "fit_residual_mm", "MEG coil to BrainSight coil\nafter the fit (mm)")):
            for j, (k, c) in enumerate(zip(COILS, COIL_COLOURS)):
                ax.bar(x + (j - 1) * .27, df[f"{k}_{key}"], .27, color=c, label=k)
            ax.axhline(0, color="k", lw=.6)
            ax.set_ylabel(ylabel)
            ax.legend(ncol=3, fontsize=8, frameon=False)
        if "brain_shift_mean_mm" in df:
            axes[2].bar(x - .2, df["brain_shift_mean_mm"], .4, color="0.4", label="mean")
            axes[2].bar(x + .2, df["brain_shift_max_mm"], .4, color="0.75", label="max")
            axes[2].set_ylabel("cortex shift vs current\ncoregistration (mm)")
            axes[2].legend(fontsize=8, frameon=False)
        axes[2].set_xticks(x, [f"sub-{s}" for s in df["subject"]], rotation=90)
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.1f}"))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=4)
    args = ap.parse_args()
    subjects = base.subject_ids() if args.all else args.subject
    rows = Parallel(n_jobs=args.n_jobs)(delayed(check)(s) for s in subjects)
    FIG.mkdir(parents=True, exist_ok=True)
    summary(rows)


if __name__ == "__main__":
    main()
