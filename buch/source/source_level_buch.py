"""Source-level reproduction of Buch et al. 2021.

Stages (run in this order; each skips what already exists):
  anatomy   FastSurfer segmentation and surfaces, watershed BEM, detailed scalp
            (mkheadsurf), Brainnetome atlas (mris_ca_label; mri_ca_register + mri_ca_label
            for the hippocampus). Hours per participant; inputs to everything else.
  coreg     MEG-MRI transform. The head frame is rebuilt from the .res4 files (no .hc).
            The authors' BrainSight coils (T1w sidecar, meg1) are in the scanner frame of
            the original MRI (anat/*_rec-original_T1w.nii.gz); the released T1, from which
            the anatomy is built, was recentred. The original MRI is registered rigidly on
            orig.mgz (mri_robust_register), the coils are moved through it into surface RAS,
            and the session's MEG coil triangle is fitted on them. sub-06 (CLICKED_COREG):
            its BrainSight points do not match its original MRI (7-21 mm off the scalp in
            all three sessions, same brain), so its coils are placed from clicked
            landmarks and fitted on the scalp instead.
  click     MNE's coregistration window to click the nasion and the two ear-canal
            entrances (only for CLICKED_COREG).
  Check figures: coreg_check_buch.py.
  (default) per participant: per-block LCMV beamformers -> 216 Brainnetome regions at 200 Hz,
            keypress decoders, replay detection, and the controls: pre- and post-training
            rest cut in 10-s blocks with one beamformer each, decoders trained on shuffled
            labels, and replay rates of all 1,024 sequences at 50 ms.
  --group   the control figures: pre-training rest in 10-s blocks, and the replay rates of all
            1,024 sequences (the paper figure, Fig. 7: figure_source_buch.py).

Paths: BUCH_BIDS, BUCH_SUBJECTS_DIR and BUCH_DERIV (see base_buch.py); the anatomy stage also
needs FreeSurfer 7.4.1 (FREESURFER_HOME, license in FS_LICENSE), FastSurfer 2.5.4
(FASTSURFER_HOME) and the Brainnetome atlas files in BUCH_SUBJECTS_DIR/BN_Atlas. The
landmarks clicked for sub-06 are in landmarks/ (see landmarks_file).

    python source_level_buch.py --stage anatomy --all
    python source_level_buch.py --stage coreg --all
    python source_level_buch.py --all --n-jobs 8
    python source_level_buch.py --group
"""
from __future__ import annotations

import argparse
import os
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import nibabel as nib
import numpy as np
from joblib import Parallel, delayed
from mne.beamformer import apply_lcmv_epochs, apply_lcmv_raw, make_lcmv
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import ttest_1samp, ttest_rel, wilcoxon

import base_buch as base

SD = base.SUBJECTS_DIR
FREESURFER_HOME = os.environ.get("FREESURFER_HOME", "/Applications/freesurfer-7.4.1")
FASTSURFER_HOME = os.environ.get("FASTSURFER_HOME", "/Applications/FastSurfer2.5.4")
FS_LICENSE = os.environ.get("FS_LICENSE", os.path.expanduser("~/license.txt"))
LANDMARKS = Path(__file__).resolve().parent / "landmarks"   # clicked for CLICKED_COREG
BN = SD / "BN_Atlas"                           # Brainnetome FreeSurfer files
HIPPOCAMPUS = ("rHipp_L", "rHipp_R", "cHipp_L", "cHipp_R")
NOISE_S = 19.999                               # [code] noise covariance: pre-rest 0-20 s
MOTOR, REST = (0.0, 9.998), (10.002, 20.0)     # [code] parts of each 20-s trial epoch
LCMV_KW = dict(reg=0.05, weight_norm="unit-noise-gain")   # [code] MNE ~0.17 defaults
COIL_OFFSETS = np.array([[0, 0, 0], [0, .005, 0], [0, .005, 0]])   # nasion, lpa, rpa (m)
CLICKED_COREG = ("06",)        # BrainSight points do not match the original MRI (see coreg)
COILS = ("NAC", "LEC", "REC")  # BrainSight names, same order as head_frame(): nas, lpa, rpa
COIL_LANDMARKS = {"NAC": ("NAS", "Nasion"), "LEC": ("LPA", "LeftEarCorner", "LeftTragus"),
                  "REC": ("RPA", "RightEarCorner", "RightTragus")}
MAX_OFF_SCALP = .010           # m; a BrainSight coil further from the scalp: frame mismatch
SHUFFLE_SEED = 20260929


# --------------------------------------------------------------------------------------
# Anatomy (FastSurfer, BEM, scalp, Brainnetome atlas) and landmark clicking
# --------------------------------------------------------------------------------------
def fs(cmd):
    """Run a shell command with FreeSurfer set up."""
    env = (f"export FREESURFER_HOME={FREESURFER_HOME} FS_FREESURFERENV_NO_OUTPUT=1 "
           f"SUBJECTS_DIR={SD} FS_LICENSE={FS_LICENSE}; "
           f"FS_OVERRIDE=1 source $FREESURFER_HOME/SetUpFreeSurfer.sh; ")
    subprocess.run(["zsh", "-c", env + cmd], check=True)


def anatomy(subject):
    s, m = f"sub-{subject}", SD / f"sub-{subject}" / "mri"
    t1 = base.BIDS / s / "ses-mri" / "anat" / f"{s}_ses-mri_acq-mprage_T1w.nii.gz"   # released
    py = f"{FASTSURFER_HOME}/venv/bin/python -s"
    if not (SD / s / "surf" / "rh.pial").exists():
        fs(f"bash {FASTSURFER_HOME}/run_fastsurfer.sh --t1 {t1} --sid {s} --sd {SD} "
           f"--py '{py}' --device mps --viewagg_device cpu --seg_only --threads 4")
        fs(f"bash {FASTSURFER_HOME}/run_fastsurfer.sh --t1 {t1} --sid {s} --sd {SD} "
           f"--py '{py}' --surf_only --3T --threads 2 --fs_license {FS_LICENSE}")
    bem = SD / s / "bem"
    if not (bem / "inner_skull.surf").exists():
        fs(f"{sys.executable} -c \"import mne; mne.bem.make_watershed_bem('{s}', '{SD}', "
           "overwrite=True)\"")
        for name in ("inner_skull", "outer_skull", "outer_skin"):
            (bem / f"{name}.surf").symlink_to(f"watershed/{s}_{name}_surface")
    if not (bem / f"{s}-head-dense.fif").exists():
        fs(f"{sys.executable} -c \"import mne; mne.bem.make_scalp_surfaces('{s}', '{SD}', "
           "force=True, overwrite=True, mri='orig.mgz')\"")
    for h in ("lh", "rh"):
        if not (SD / s / "label" / f"{h}.BN_Atlas.annot").exists():
            fs(f"mris_ca_label -l {SD}/{s}/label/{h}.cortex.label {s} {h} "
               f"{SD}/{s}/surf/{h}.sphere.reg {BN}/{h}.BN_Atlas.gcs {SD}/{s}/label/{h}.BN_Atlas.annot")
    if not (m / "transforms" / "talairach.m3z").exists():      # FreeSurfer -careg step
        fs(f"cd {m} && mri_ca_register -align-after -nobigventricles -mask brainmask.mgz "
           f"-T transforms/talairach.lta -threads 1 norm.mgz "
           f"$FREESURFER_HOME/average/RB_all_2020-01-02.gca transforms/talairach.m3z")
    if not (m / "BN_Atlas_subcortex.mgz").exists():
        fs(f"mri_ca_label {m}/brain.mgz {m}/transforms/talairach.m3z "
           f"{BN}/BN_Atlas_subcortex.gca {m}/BN_Atlas_subcortex.mgz")


def landmarks_file(subject):
    """The landmarks clicked in MNE's coregistration window (click stage), or else the ones
    shipped in landmarks/, with which the paper's coregistration was made."""
    f = SD / f"sub-{subject}" / "bem" / f"sub-{subject}-fiducials.fif"
    return f if f.exists() else LANDMARKS / f.name


def click(subjects):
    """Click LPA, nasion and RPA in MNE's coregistration window, save, close."""
    for s in subjects:
        if s not in CLICKED_COREG or landmarks_file(s).exists():
            continue
        print(f"sub-{s}: click LPA, nasion, RPA on the head, 'Save MRI Fid.', close")
        mne.gui.coregistration(subject=f"sub-{s}", subjects_dir=str(SD), head_high_res=True,
                               block=True)


# --------------------------------------------------------------------------------------
# Coregistration
# --------------------------------------------------------------------------------------
def head_frame(subject, label):
    """dev_head_t and coil positions of a run (the .ds folders have no .hc file).
    Returns (dev_head_t, coils in head coordinates: nasion, lpa, rpa).
    """
    from mne.coreg import fit_matched_points
    from mne.io.ctf.res4 import _read_res4
    from mne.transforms import Transform, apply_trans, get_ras_to_neuromag_trans
    info = base.read_raw(subject, label, preload=False).info
    f = (base.BIDS / f"sub-{subject}" / f"ses-{base.SESSION}" / "meg" /
         f"sub-{subject}_ses-{base.SESSION}_coordsystem.json")
    coil = {k: np.array(v) / 100 for k, v in json.loads(f.read_text())["HeadCoilCoordinates"].items()}
    ctf_to_head = get_ras_to_neuromag_trans(coil["nasion"], coil["lpa"], coil["rpa"])
    src, tgt = [], []
    for ch in _read_res4(str(base.meg_path(subject, label)))["chs"]:
        if ch["sensor_type_index"] == 5 and ch["ch_name"] in info["ch_names"]:
            src.append(info["chs"][info["ch_names"].index(ch["ch_name"])]["loc"][:3])
            tgt.append(ch["head_coil"]["pos"][0])
    T = fit_matched_points(np.array(src), apply_trans(ctf_to_head, np.array(tgt)), out="trans")
    coils = np.array([apply_trans(ctf_to_head, coil[k]) for k in ("nasion", "lpa", "rpa")])
    return Transform("meg", "head", T), coils


class Scalp:
    """Signed distance (m, > 0 outside) to the detailed scalp surface (mkheadsurf)."""
    def __init__(self, subject):
        rr, tris = mne.read_surface(SD / f"sub-{subject}" / "surf" / "lh.seghead")
        self.rr = rr / 1e3
        self.nn = mne.surface.complete_surface_info({"rr": self.rr, "tris": tris})["nn"]
        self.tree = cKDTree(self.rr)

    def distance(self, p):
        d, i = self.tree.query(p)
        return np.sign(np.sum((p - self.rr[i]) * self.nn[i], -1)) * d


def original_t1(subject):
    return (base.BIDS / f"sub-{subject}" / "ses-mri" / "anat" /
            f"sub-{subject}_ses-mri_acq-mprage_rec-original_T1w.nii.gz")


def original_to_mri(subject):
    """4x4 (mm) from the original MRI's scanner RAS to surface RAS (MNE 'mri'): rigid
    registration of the original MRI on orig.mgz (mri_robust_register, cached as an LTA,
    RAS to RAS), then orig.mgz scanner RAS -> surface RAS."""
    lta = SD / f"sub-{subject}" / "mri" / "transforms" / "original_to_orig.lta"
    if not lta.exists():
        fs(f"mri_robust_register --mov {original_t1(subject)} "
           f"--dst {SD}/sub-{subject}/mri/orig.mgz --lta {lta} --satit --iscale "
           f"> {lta.with_suffix('.log')} 2>&1")
    lines = lta.read_text().splitlines()
    i = next(k for k, line in enumerate(lines) if line.strip() == "1 4 4")
    assert "LINEAR_RAS_TO_RAS" in "".join(lines[:i])
    ras_to_ras = np.array([[float(v) for v in lines[i + 1 + r].split()] for r in range(4)])
    orig = nib.load(SD / f"sub-{subject}" / "mri" / "orig.mgz")
    return orig.header.get_vox2ras_tkr() @ np.linalg.inv(orig.affine) @ ras_to_ras


def brainsight_coils(subject, session=base.SESSION):
    """The session's BrainSight coils (nasion, lpa, rpa) in surface RAS (m), and a note.

    A coil more than 50 mm from its landmark is a corrupt entry (sub-12, LEC-meg1); it is
    rebuilt from the session's landmark plus the coil-landmark offset of another session.
    """
    from mne.transforms import apply_trans
    meta = json.loads((base.BIDS / f"sub-{subject}" / "ses-mri" / "anat" /
                       f"sub-{subject}_ses-mri_acq-mprage_T1w.json").read_text())
    hc = {k: np.array(v, float) for k, v in meta["HeadCoilCoordinates"].items()}
    land = {k: np.array(v, float) for k, v in meta["AnatomicalLandmarkCoordinates"].items()}

    def landmark(coil, ses):
        return next((land[f"{n}-{ses}"] for n in COIL_LANDMARKS[coil] if f"{n}-{ses}" in land),
                    None)

    coils, notes = [], []
    for k in COILS:
        c, lm = hc[f"{k}-{session}"], landmark(k, session)
        if lm is not None and np.linalg.norm(c - lm) > 50:
            for other in ("meg1", "meg2", "meg3"):
                o, lo = hc.get(f"{k}-{other}"), landmark(k, other)
                if other != session and o is not None and lo is not None \
                        and np.linalg.norm(o - lo) < 50:
                    c = lm + o - lo
                    notes.append(f"{k}-{session} corrupt, rebuilt from "
                                 f"{COIL_LANDMARKS[k][0]}-{session} + offset in {other}")
                    break
        coils.append(c)
    return apply_trans(original_to_mri(subject), np.array(coils)) / 1e3, "; ".join(notes)


def clicked_coils(subject, scalp):
    """CLICKED_COREG: coils placed from the clicked landmarks (ear coils 5 mm forward),
    then the session's coil triangle placed near them with every coil on the scalp."""
    from mne.coreg import fit_matched_points
    from mne.transforms import apply_trans
    pts = {p["ident"]: p["r"] for p in mne.io.read_fiducials(landmarks_file(subject))[0]}
    init = np.array([pts[2], pts[1], pts[3]]) + COIL_OFFSETS
    _, tri = head_frame(subject, "training")
    p0 = apply_trans(fit_matched_points(tri, init, out="trans"), tri)
    c = p0.mean(0)
    place = lambda x: (p0 - c) @ Rotation.from_rotvec(x[:3]).as_matrix().T + c + x[3:]
    x = least_squares(lambda x: np.r_[((place(x) - init) / .005).ravel(),
                                      scalp.distance(place(x)) / .001], np.zeros(6)).x
    return place(x)


def coregister(subject):
    """MRI -> head transform: the session's MEG coil triangle fitted on the BrainSight
    coils (CLICKED_COREG: on coils placed from clicked landmarks)."""
    from mne.coreg import fit_matched_points
    from mne.transforms import Transform
    path = base.RESULTS / "coreg" / f"sub-{subject}-trans.fif"
    if path.exists():
        return path
    scalp = Scalp(subject)
    _, tri = head_frame(subject, "training")
    if subject in CLICKED_COREG:
        coils, note = clicked_coils(subject, scalp), "coils from clicked landmarks"
    else:
        coils, note = brainsight_coils(subject)
        off = np.abs(scalp.distance(coils)).max()
        if off > MAX_OFF_SCALP:
            raise RuntimeError(f"sub-{subject}: a BrainSight coil is {1e3 * off:.0f} mm off the "
                               "scalp; check the frames (or add the subject to CLICKED_COREG)")
    T = fit_matched_points(coils, tri, out="trans")
    path.parent.mkdir(parents=True, exist_ok=True)
    mne.write_trans(path, Transform("mri", "head", T), overwrite=True)
    print(f"sub-{subject}: coils to scalp " + " ".join(f"{1e3 * d:+.1f}" for d in scalp.distance(coils))
          + " mm" + (f" ({note})" if note else ""), flush=True)
    return path


# --------------------------------------------------------------------------------------
# Head model, regions, beamformers
# --------------------------------------------------------------------------------------
def head_model(subject):
    """Single-shell BEM (inner skull, ico=None, 0.3 S/m) and oct6 + 5-mm hippocampal
    volume source space ([code] bem.py), cached."""
    s = f"sub-{subject}"
    d = base.RESULTS / "headmodel"
    d.mkdir(parents=True, exist_ok=True)
    f_bem, f_src = d / f"{s}-bem-sol.fif", d / f"{s}-src.fif"
    if not f_bem.exists():
        model = mne.make_bem_model(s, ico=None, conductivity=[0.3], subjects_dir=SD)
        mne.write_bem_solution(f_bem, mne.make_bem_solution(model), overwrite=True)
    bem = mne.read_bem_solution(f_bem)
    if not f_src.exists():
        src = mne.setup_source_space(s, spacing="oct6", subjects_dir=SD, add_dist=False)
        lut = {l.split()[1]: int(l.split()[0]) for l in open(BN / "BN_Atlas_246_LUT.txt")
               if l[:1].isdigit()}
        src += mne.setup_volume_source_space(
            s, pos=5.0, mri=str(SD / s / "mri" / "BN_Atlas_subcortex.mgz"),
            volume_label={k: lut[k] for k in HIPPOCAMPUS}, bem=bem, subjects_dir=SD,
            add_interpolator=False)
        mne.write_source_spaces(f_src, src, overwrite=True)
    return bem, mne.read_source_spaces(f_src)


def region_matrix(subject, src):
    """(n_regions, n_sources): sign-flipped mean within each Brainnetome cortical region
    and each medial-wall 'Unknown' region (as FreeSurfer 6 labelled it), plain mean within
    each hippocampal volume -> 210 + 2 + 4 = 216 regions"""
    s = f"sub-{subject}"
    labels = mne.read_labels_from_annot(s, "BN_Atlas", subjects_dir=SD)
    for h in ("lh", "rh"):
        annot = nib.freesurfer.read_annot(SD / s / "label" / f"{h}.BN_Atlas.annot")[0]
        pos = mne.read_surface(SD / s / "surf" / f"{h}.white")[0] / 1e3
        v = np.flatnonzero(annot < 0)
        labels.append(mne.Label(v, pos=pos[v], hemi=h, name=f"Unknown-{h}", subject=s))
    off = np.cumsum([0] + [x["nuse"] for x in src])
    rows = []
    for lab in sorted(labels, key=lambda l: l.name):
        h = int(lab.hemi == "rh")
        sel = np.intersect1d(src[h]["vertno"], lab.vertices)
        row = np.zeros(off[-1])
        if sel.size:
            row[off[h] + np.searchsorted(src[h]["vertno"], sel)] = (
                mne.label_sign_flip(lab, src[:2]) / sel.size)
        rows.append(row)
    for k in range(2, len(src)):
        row = np.zeros(off[-1])
        row[off[k]:off[k + 1]] = 1.0 / src[k]["nuse"]
        rows.append(row)
    return np.array(rows)


class Beamforming:
    """Forward model of one run and the projection of its beamformed data to regions."""

    def __init__(self, subject, raw, src, bem, trans, signed):
        fwd = mne.make_forward_solution(raw.info, trans=trans, src=src, bem=bem, meg=True,
                                        eeg=False, ignore_ref=False)
        self.fwd = mne.convert_forward_solution(fwd, surf_ori=True)
        self.A = region_matrix(subject, self.fwd["src"])        # sources outside the
        self.nn = np.concatenate([s["nn"][s["vertno"]] for s in self.fwd["src"]])   # skull
        self.signed = signed                                    # are dropped by MNE

    def filters(self, info, data_cov, noise_cov):
        """LCMV; rank = the smaller of the data and noise ranks (ICA is fitted per run)."""
        r = min(mne.compute_rank(c, info=info)["mag"] for c in (data_cov, noise_cov))
        return make_lcmv(info, self.fwd, data_cov, noise_cov=noise_cov, rank={"mag": r},
                         pick_ori="vector" if self.signed else None, **LCMV_KW)

    def project(self, stc):
        """Region time courses at 600 Hz: signed (vector output on each source's normal,
        z for the hippocampus) or magnitudes (MNE 0.17 combine_xyz)."""
        data = np.einsum("ijk,ij->ik", stc.data, self.nn) if stc.data.ndim == 3 else stc.data
        return self.A @ data

    def regions(self, stc):
        return to_200hz(self.project(stc))

    def continuous(self, raw, filt, step_s=10.0):
        """A whole run beamformed in 10-s chunks, then resampled once (n_times, n_regions)."""
        step = int(step_s * raw.info["sfreq"])
        parts = [self.project(apply_lcmv_raw(raw, filt, start=a, stop=min(a + step, raw.n_times)))
                 for a in range(0, raw.n_times, step)]
        return to_200hz(np.concatenate(parts, 1)).T


def to_200hz(x):
    """Resample to 200hz."""
    return mne.filter.resample(x, down=base.SFREQ_RAW / base.SFREQ, npad=0, window="boxcar")


def raw_with_head(subject, label):
    raw = base.clean_raw(subject, label).pick(["meg", "ref_meg"])
    with raw.info._unlock():
        raw.info["dev_head_t"] = head_frame(subject, label)[0]
    return raw


def epoch(raw, t0, tmax):
    """trial epoch: from t0 (s) to t0 + tmax, baseline = whole-epoch mean."""
    return mne.Epochs(raw, [[raw.first_samp + int(round(t0 * raw.info["sfreq"])), 0, 1]],
                      tmin=0, tmax=tmax, baseline=(None, None), preload=True)


def block_regions(bf, raw, noise_cov, t0, tmax):
    """Rest segment 10.002 s -> tmax of a 20-s epoch, beamformed on its own covariance."""
    seg = epoch(raw, t0, tmax).crop(REST[0], tmax)
    filt = bf.filters(seg.info, mne.compute_covariance(seg, method="empirical"), noise_cov)
    return bf.regions(apply_lcmv_epochs(seg, filt)[0]).T


def concat(segments):
    lengths = [len(s) for s in segments]
    ends = np.cumsum(lengths)
    return np.concatenate(segments), list(zip(ends - lengths, ends))


def ten_s_blocks(bf, raw, noise_cov, start):
    """Control: a rest run cut in 9.998-s blocks from `start` (s), each beamformed on its
    own covariance like an inter-practice rest. Each block's 20-s epoch begins 10.002 s
    before the block, so `start` must be at least 10.002 s."""
    step = REST[1] - REST[0]
    return concat([block_regions(bf, raw, noise_cov, t - REST[0], REST[1])
                   for t in np.arange(start, raw.times[-1] - step, step)])


def source_data(subject, signed, with_pre=True):
    """Keypress epochs and rest periods in source space. with_pre=False skips the
    pre-training rest (its first 20 s are still read for the noise covariance)."""
    bem, src = head_model(subject)
    trans = coregister(subject)
    sf = base.SFREQ_RAW

    raw = raw_with_head(subject, "pre")
    noise_cov = mne.compute_raw_covariance(raw, tmin=0, tmax=NOISE_S, method="empirical")
    rests = {}
    if with_pre:
        bf = Beamforming(subject, raw, src, bem, trans, signed)
        filt = bf.filters(raw.info, mne.compute_raw_covariance(raw, tmin=base.PRE_CROP_S,
                                                               method="empirical"), noise_cov)
        pre = bf.continuous(raw, filt)[int(base.PRE_CROP_S * base.SFREQ):]
        rests = {"pre": (pre, [(0, len(pre))]),
                 "pre10": ten_s_blocks(bf, raw, noise_cov, base.PRE_CROP_S)}

    raw = raw_with_head(subject, "training")
    bf = Beamforming(subject, raw, src, bem, trans, signed)
    onset, key, trial = base.keypresses(subject, raw.times[-1])
    half = int(round(base.EPOCH_HALF_S * base.SFREQ))
    X_tr = np.full((len(key), bf.A.shape[0], 2 * half + 1), np.nan)
    segs = []
    ev = base.load_events(subject)
    for n, (t0, _) in base.trial_times(ev, "StartPractice", "StopPractice").items():
        end = min(REST[1], raw.times[-1] - t0)
        if t0 < 0 or end < MOTOR[1]:
            continue                    # practice not fully recorded (e.g., trial 1)
        motor = epoch(raw, t0, end).crop(*MOTOR)
        f_motor = bf.filters(motor.info, mne.compute_covariance(motor, method="empirical"),
                             noise_cov)
        segs.append(block_regions(bf, raw, noise_cov, t0, end))
        idx = np.flatnonzero(trial == n)
        if idx.size:
            kp = mne.Epochs(raw, np.column_stack([raw.first_samp + np.round(onset[idx] * sf).astype(int),
                                                  np.zeros(idx.size, int), np.ones(idx.size, int)]),
                            tmin=-0.5, tmax=0.5 - 1 / sf, baseline=None, preload=True)
            for i, stc in zip(idx[kp.selection], apply_lcmv_epochs(kp, f_motor)):
                X_tr[i] = bf.regions(stc)[:, 100 - half: 100 + half + 1]   # t = 0 at 100
    ok = ~np.isnan(X_tr).any((1, 2))
    rests["inter"] = concat(segs)

    raw = raw_with_head(subject, "post")
    bf = Beamforming(subject, raw, src, bem, trans, signed)
    filt = bf.filters(raw.info, mne.compute_raw_covariance(raw, method="empirical"), noise_cov)
    post = bf.continuous(raw, filt)
    rests["post"] = (post, [(0, len(post))])
    rests["post10"] = ten_s_blocks(bf, raw, noise_cov, REST[0])   # from 10 s on
    return X_tr[ok], key[ok], rests


# --------------------------------------------------------------------------------------
# Per participant: decoding, detection, controls
# --------------------------------------------------------------------------------------
def process(subject, variant):
    d = base.out_dir(subject, variant)
    if (d / "controls.npz").exists() or (d / "skipped").exists():
        print(f"sub-{subject}: done, skipped")
        return
    X_tr, key, rests = source_data(subject, variant.startswith("source_signed"))
    dec = base.run_subject(d / "replay.npz", X_tr, key,
                           {k: rests[k] for k in ("pre", "inter", "post")})
    if dec is None:
        (d / "skipped").touch()
        return
    keep = base.correct_sequence_mask(key)
    shuf = base.train_decoder(X_tr[keep], key[keep], params=dec["params"],
                              shuffle_seed=SHUFFLE_SEED)
    out = {"pre10_rates": base.rates(dec["estimator"], *rests["pre10"], dec["theta"])}
    out["shuffled_confusion"] = shuf["cv_confusion"]
    for label in ("pre", "pre10", "inter"):
        X, bounds = rests[label]
        out[f"shuffled_{label}_rates"] = base.rates(shuf["estimator"], X, bounds, shuf["theta"])
        out[f"all_{label}_50ms"] = np.array([det.size * base.SFREQ / len(X) for det in
                                             base.detect(dec["estimator"], X, bounds, 2,
                                                         dec["theta"], list(range(1024)))])
    out.update(post_control_rates(dec, shuf, rests))
    np.savez_compressed(d / "controls.npz", **out)


def post_control_rates(dec, shuf, rests):
    """Post-training rest in 10-s blocks (decoder), and post-training rest with one
    beamformer (shuffled-label decoder)."""
    return {"post10_rates": base.rates(dec["estimator"], *rests["post10"], dec["theta"]),
            "shuffled_post_rates": base.rates(shuf["estimator"], *rests["post"], shuf["theta"])}


# --------------------------------------------------------------------------------------
# Group figures for the controls
# --------------------------------------------------------------------------------------
def control_figures(variant):
    subjects, D = base.load_group(variant)
    C = [np.load(base.RESULTS / variant / s / "controls.npz") for s in subjects]
    out = base.fig_dir(variant)
    i50 = base.TSCLS.index(2)
    true = {"pre": np.stack([d["pre_rates"][0] for d in D]),
            "pre10": np.stack([c["pre10_rates"][0] for c in C]),
            "inter": np.stack([d["inter_rates"][0] for d in D])}
    shuf = {k: np.stack([c[f"shuffled_{k}_rates"][0] for c in C]) for k in true}
    ba = np.array([np.mean(np.diag(c["shuffled_confusion"]) / c["shuffled_confusion"].sum(1))
                   for c in C])
    names = ("Pre-training rest\none beamformer", "Pre-training rest\n10-s blocks",
             "Inter-practice rest")
    fig, axes = plt.subplots(2, 2, figsize=(19, 12), gridspec_kw={"width_ratios": [1.3, 1]})
    for row, (series, lab) in enumerate(((true, "decoders"),
                                         (shuf, f"decoders on shuffled labels "
                                                f"(balanced accuracy {100 * ba.mean():.1f}%)"))):
        base.curves_panel(axes[row, 0], series, [("pre10", "pre"), ("inter", "pre10")])
        axes[row, 0].set_title(f"{'AB'[row]}1. {lab}", loc="left", fontweight="bold")
        base.dots_panel(axes[row, 1], np.column_stack([series[k][:, i50] for k in series]),
                        tuple(series), names)
        axes[row, 1].set_ylabel("Forward (41324) replays per second, 50 ms")
        axes[row, 1].set_title(f"{'AB'[row]}2. 50 ms (paired t-tests)", loc="left", fontweight="bold")
    fig.suptitle("Control: pre-training rest beamformed in 10-s blocks", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "control_10s_blocks.pdf", bbox_inches="tight")
    plt.close(fig)

    all_ = {k: np.stack([c[f"all_{k}_50ms"] for c in C]) for k in ("pre", "pre10", "inter")}
    same = np.array([sorted(s) == sorted(base.TARGETS["forward"]) for s in map(tuple, base.ALL_SEQS)])
    same[base.FWD] = False
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, k in zip(axes, ("inter", "pre10")):
        delta = all_[k] - all_["pre"]
        m = delta.mean(0)
        rank = int((m > m[base.FWD]).sum()) + 1
        p = wilcoxon(delta[:, base.FWD], delta[:, same].mean(1))[1]
        ax.scatter(all_["pre"].mean(0)[~same], m[~same], s=8, color="0.7", label="other sequences")
        ax.scatter(all_["pre"].mean(0)[same], m[same], s=10, color="#dd6b20",
                   label="other orders of 4,4,1,3,2")
        for (name, seq), c in zip(base.TARGETS.items(), ("#3b3bb3", "#38a169", "k")):
            i = base.seq_index(seq)
            ax.scatter(all_["pre"].mean(0)[i], m[i], s=70, color=c, edgecolor="k", zorder=5,
                       label=f"{name}: {m[i]:+.2f}/s")
        ax.axhline(0, color="0.5", lw=.8)
        ax.set_xlabel("Rate in pre-training rest, one beamformer (/s)")
        ax.set_ylabel(f"Change ({k} - pre, /s)")
        ax.legend(fontsize=8, frameon=False)
        ax.set_title(f"{k} - pre, all 1,024 sequences at 50 ms: 41324 ranks {rank}\n"
                     f"41324 vs its other orders {m[base.FWD]:+.2f} vs {m[same].mean():+.2f}/s, "
                     f"Wilcoxon {base.pstr(p)}", loc="left", fontsize=10)
        print(f"{k} - pre: 41324 {m[base.FWD]:+.2f}/s, rank {rank}/1024; other orders "
              f"{m[same].mean():+.2f}/s (Wilcoxon {base.pstr(p)})")
    fig.tight_layout()
    fig.savefig(out / "control_specificity.pdf", bbox_inches="tight")
    plt.close(fig)
    for lab, s in (("decoders", true), ("shuffled-label decoders", shuf)):
        v = {k: s[k][:, i50] for k in s}
        print(f"{lab}: forward 50 ms pre {v['pre'].mean():.2f} / pre10 {v['pre10'].mean():.2f} / "
              f"inter {v['inter'].mean():.2f}; pre10 vs pre {base.pstr(ttest_rel(v['pre10'], v['pre'])[1])}, "
              f"inter vs pre10 {base.pstr(ttest_rel(v['inter'], v['pre10'])[1])}")
    print(f"shuffled-label decoders: balanced accuracy {100 * ba.mean():.1f}% "
          f"(vs 25%: {base.pstr(ttest_1samp(ba, .25)[1])})")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--stage", choices=("anatomy", "click", "coreg"))
    ap.add_argument("--group", action="store_true")
    ap.add_argument("--magnitude", action="store_true", help="magnitudes as in [code]")
    ap.add_argument("--n-jobs", type=int, default=1, help="participants in parallel")
    args = ap.parse_args()
    variant = "source_magnitude" if args.magnitude else "source_signed"
    if args.group:
        control_figures(variant)
        return
    subjects = base.subject_ids() if args.all else (args.subject or [])
    if args.stage == "click":
        click(subjects)
        return
    job = {"anatomy": anatomy, "coreg": coregister}.get(args.stage)
    Parallel(n_jobs=args.n_jobs)(delayed(job)(s) if job else delayed(process)(s, variant)
                                 for s in subjects)


if __name__ == "__main__":
    main()
