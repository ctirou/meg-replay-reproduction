"""Functions specific to the visuomotor dataset. The functions shared with the other datasets are in replay_common.

events                 int_to_unicode, add_rest_events_eyetracker, rest_events_per_run: from base.py of slearn
OSL                    detect_osl_bads_files, apply_osl_bads, check_channels, epochs_bad_mask: from osl_utils.py
classifiers and TDLM   scale_samples (base.py), and make_l1_pipeline, fit_label_pipeline, predict_rest,
                       transition_matrix, n_breaks_used, each defined before in several of the scripts
"""
import mne
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from replay_common import preprocessing
from replay_common.osl import add_bads, detect_bads_matlab


# ===== events =====

def int_to_unicode(array):
    return "".join(
        [str(chr(int(ii))) for ii in array]
    )  # integers as characters, for Levenshtein.editops


def add_rest_events_eyetracker(raw, verbose, pupil_ch="UADC012-2800", stim_channel="UPPT001",
                               sat_thresh=-4.5, min_gap=5.0, closed_wait=0.05,
                               offset_252=6.84, offset_253=7.0, offset_end=8.75, max_dev=0.5):
    """Add the onsets of the short rest periods from the eye-tracker analog output.

    In task.py (close_to_break), after the last response of a block the task waits until
    the eye tracker loses the pupil for more than `closed_wait` s (eyes closing, or a blink),
    then runs the rest countdown (beep 1 s before its end). The EyeLink analog output
    saturates (~ -4.95 V) while the pupil is lost, so the rest onset is the start of the
    first saturation lasting > closed_wait after the last trigger of the block, + closed_wait.
    The rest is also locked to the next trigger (252: rest + 1.75 s wait + data flush;
    253: rest + 2 s wait in meg_on_off('stop'); last 253 of the session: rest + 1.75 s + 2 s),
    which is used to check the eye-based onset
    and as a fallback when it is missing or off by more than `max_dev` s.
    Breaks following a random block (21-25) are coded 404, after a sequence block 402.
    Must be called on the raw at its original sfreq (before resampling), as add_rest_events.
    """
    sfreq = raw.info["sfreq"]
    events = mne.find_events(raw, stim_channel=[stim_channel], shortest_event=1, verbose=verbose)

    closed = raw.get_data(picks=[pupil_ch])[0] < sat_thresh
    # samples where concatenated runs meet, in the same sample frame as events
    bnd_events, _ = mne.events_from_annotations(
        raw, event_id=lambda desc: 1 if "boundary" in desc else None, regexp=None, verbose=verbose)
    boundaries = bnd_events[:, 0]

    stims = np.r_[21:26, 31:36, 41:46, 51:56, 61:66, 71:76, 81:86]
    # all codes are kept: the last response of a block can be corrupted by an overlapping
    # stimulus trigger (e.g. 101 | 41 = 109), which would otherwise hide the break
    task = events

    rest_events, devs, n_eye, n_fallback, n_skipped, n_pauses = [], [], 0, 0, 0, 0
    i_block = 0  # index in task of the first event of the current block
    for i in range(len(task) - 1):
        t, _, code = task[i]
        t_next, _, next_code = task[i + 1]
        # a break is a > min_gap s silence after the last trigger of a block, ended by the next block
        # start (252), a recording stop (253) or the end of the run; other long silences are pauses within a block
        if code in (252, 253) or (t_next - t) / sfreq < min_gap:
            continue
        crosses_run = np.any((boundaries > t) & (boundaries <= t_next))
        if next_code not in (252, 253) and not crosses_run:
            n_pauses += 1
            if verbose:
                print(f"Pause of {(t_next - t) / sfreq:.1f} s within a block after trigger {code} at {t / sfreq:.1f} s, ignored")
            continue

        # first pupil loss lasting > closed_wait between the last trigger of the block and the next one
        seg = closed[t - raw.first_samp:t_next - raw.first_samp].astype(int)
        edges = np.diff(np.r_[0, seg, 0])
        starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
        runs = np.where(ends - starts > closed_wait * sfreq)[0]
        t_eye = t + starts[runs[0]] + int(round(closed_wait * sfreq)) if len(runs) else None

        # onset expected from the next trigger, if it belongs to the same run
        t_trig = None
        if next_code in (252, 253) and not crosses_run:
            if next_code == 252:
                offset = offset_252
            elif np.any(np.isin(task[i + 1:, 2], stims)):
                offset = offset_253
            else:  # end of session: extra core.wait(1.75) before meg_on_off('stop')
                offset = offset_end
            t_trig = t_next - int(round(offset * sfreq))

        if t_eye is not None and t_trig is not None:
            devs.append((t_eye - t_trig) / sfreq)
        if t_eye is not None and (t_trig is None or abs(t_eye - t_trig) / sfreq <= max_dev):
            t_rest = t_eye
            n_eye += 1
        elif t_trig is not None:
            t_rest = t_trig
            n_fallback += 1
            if verbose:
                print(f"Break after trigger {code} at {t / sfreq:.1f} s: no eye closure consistent with "
                      f"trigger {next_code}, using the trigger offset")
        else:
            n_skipped += 1
            print(f"Break after trigger {code} at {t / sfreq:.1f} s: no eye closure nor usable trigger, skipped")
            i_block = i + 1
            continue

        # label from the majority of the block's stimuli, robust to parasite triggers
        block_stims = task[i_block:i + 1][np.isin(task[i_block:i + 1, 2], stims), 2]
        rest_code = 404 if np.mean(np.isin(block_stims, np.r_[21:26])) > 0.5 else 402
        rest_events.append([t_rest, 0, rest_code])
        i_block = i + 1

    rest_events = np.array(rest_events, dtype=events.dtype).reshape(-1, 3)
    print(f"Rest events: {len(rest_events)} breaks ({np.sum(rest_events[:, 2] == 404)} x 404, "
          f"{np.sum(rest_events[:, 2] == 402)} x 402) - {n_eye} from eye closure, "
          f"{n_fallback} from trigger offsets, {n_skipped} skipped, {n_pauses} within-block pauses ignored")
    if len(devs):
        print(f"Eye - trigger onset (s): median {np.median(devs):.3f}, 5-95% "
              f"[{np.percentile(devs, 5):.3f}, {np.percentile(devs, 95):.3f}], min {np.min(devs):.3f}, max {np.max(devs):.3f}")

    events = np.vstack((events, rest_events))
    return events[np.argsort(events[:, 0], kind="stable")]


def rest_events_per_run(raw_fnames, verbose, pupil_ch="UADC012-2800", stim_channel="UPPT001"):
    """Events (task triggers + rest onsets 402/404) of each run, at the original sfreq, so that each run can be
    resampled on its own (raw.resample(..., events=run_events)) before filtering and ICA.
    add_rest_events_eyetracker needs the original sfreq and the run boundaries, so it is run on the concatenation
    of the runs restricted to the trigger and pupil channels (light), then the events are split back per run,
    in the sample frame of each run (raw.first_samp based). After per-run resampling, put them back together with
    mne.concatenate_events(events_list, first_samps, last_samps) before mne.concatenate_raws."""
    light = []
    for fname in raw_fnames:
        r = mne.io.read_raw_fif(fname, preload=False, verbose=verbose).pick([stim_channel, pupil_ch]).load_data()
        light.append(r)
    first_samps = [r.first_samp for r in light]
    n_times = [r.n_times for r in light]
    for r in light:
        r.info['dev_head_t'] = light[0].info['dev_head_t']
    concat = mne.concatenate_raws(light, verbose=verbose)
    events = add_rest_events_eyetracker(concat, verbose, pupil_ch=pupil_ch, stim_channel=stim_channel)

    # start of each run in the concatenated sample frame
    starts = first_samps[0] + np.r_[0, np.cumsum(n_times)[:-1]]
    events_per_run = []
    for start, n, first in zip(starts, n_times, first_samps):
        ev = events[(events[:, 0] >= start) & (events[:, 0] < start + n)].copy()
        ev[:, 0] += first - start
        events_per_run.append(ev)
    assert sum(len(ev) for ev in events_per_run) == len(events)
    return events_per_run


# ===== OSL bad channels and segments =====

OSL_ALPHA = 0.05
OSL_MATLAB_SEGMENT_LEN = 100 # samples at 100 Hz, the 1 s windows of the MATLAB OSL
OSL_MATLAB_MAX_ITER = 5
OSL_MATLAB_MAX_BAD_CHANNELS = 10
OSL_SEGMENT_SEC = 1. # detect_osl_bads_files: windows in s at the original sfreq (OSL_MATLAB_SEGMENT_LEN samples at 100 Hz)


def detect_osl_bads_files(raw_fnames, out_dir, l_freq=1., iir_params=None, segment_sec=OSL_SEGMENT_SEC,
                          overwrite=False, n_jobs=None, verbose='error'):
    """detect_bads_matlab on each file of raw_fnames at its original sampling rate, before any resampling, filtering
    or ICA. The detection runs on the magnetometers, high-passed at l_freq Hz (IIR, iir_params), in windows of
    segment_sec s: OSL_MATLAB_SEGMENT_LEN samples at 100 Hz, i.e. 1 s, as in the MATLAB OSL.

    The bad channels of all the files (file header and OSL) are pooled, as in 01_preprocessing.py: mne.concatenate_raws
    needs the same bads in every run, and the classifiers need the same channels in the task and in the rest.

    The results are saved to out_dir: the annotations of each file (<stem>-annot.fif, with the new BAD_segment
    annotations), the bad channels (osl_bad_channels.tsv) and the parameters (osl_params.json). They are read back
    instead of being detected again, unless overwrite, a file is missing, or the parameters changed.

    Returns:
        (bads, annotations): the pooled bad channels and {file name: mne.Annotations}, to pass to apply_osl_bads
    """
    import json
    from pathlib import Path
    raw_fnames = [Path(f) for f in raw_fnames]
    out_dir = Path(out_dir)
    annot_files = {f.name: out_dir / f"{f.name.replace('_meg.fif', '').replace('.fif', '')}-annot.fif"
                   for f in raw_fnames}
    bads_file, params_file = out_dir / 'osl_bad_channels.tsv', out_dir / 'osl_params.json'
    params = dict(files=sorted(annot_files), l_freq=l_freq, iir_params=iir_params, segment_sec=segment_sec,
                  alpha=OSL_ALPHA, max_iter=OSL_MATLAB_MAX_ITER, max_bad_channels=OSL_MATLAB_MAX_BAD_CHANNELS)

    saved = [bads_file, params_file] + list(annot_files.values())
    if not overwrite and all(f.exists() for f in saved) and json.loads(params_file.read_text()) == params:
        bads_rows = pd.read_csv(bads_file, sep='\t', keep_default_na=False)
        bads = [ch for ch in bads_rows.channels.iloc[-1].split(';') if ch]
        print(f"OSL bads read from {out_dir}: {len(bads)} bad channel(s) {bads}")
        return bads, {name: mne.read_annotations(f) for name, f in annot_files.items()}

    out_dir.mkdir(parents=True, exist_ok=True)
    bads_participant, bads_rows, annotations = set(), [], {}
    for fname in raw_fnames:
        raw = mne.io.read_raw_fif(fname, preload=False, verbose=verbose)
        add_bads(bads_participant, bads_rows, fname.name, 'header', raw.info['bads'])
        # only the magnetometers are loaded (the detection uses nothing else): at the original sfreq, the whole file
        # would take several GB
        raw.pick(mne.pick_types(raw.info, meg='mag', ref_meg=False, exclude=[])).load_data(verbose=verbose)
        raw.filter(l_freq=l_freq, h_freq=None, method='iir', iir_params=iir_params, n_jobs=n_jobs, verbose=verbose)
        segment_len = int(round(segment_sec * raw.info['sfreq']))
        osl_bads = detect_bads_matlab(raw, segment_len=segment_len, alpha=OSL_ALPHA, max_iter=OSL_MATLAB_MAX_ITER,
                                      max_bad_channels=OSL_MATLAB_MAX_BAD_CHANNELS, label=fname.name)
        add_bads(bads_participant, bads_rows, fname.name, 'osl_matlab', osl_bads)
        annotations[fname.name] = raw.annotations
        raw.annotations.save(annot_files[fname.name], overwrite=True, verbose=verbose)
        del raw

    bads = sorted(bads_participant)
    print(f"{len(bads)} bad channel(s) over all the files: {bads}")
    bads_rows.append(dict(file='all', source='pooled', n_channels=len(bads), channels=';'.join(bads)))
    pd.DataFrame(bads_rows).to_csv(bads_file, sep='\t', index=False)
    params_file.write_text(json.dumps(params, indent=2))
    return bads, annotations


def apply_osl_bads(raw, bads, annotations, fname, drop=True):
    """Puts on raw (in place) the annotations of its file and the pooled bad channels found by detect_osl_bads_files.

    drop=True: the bad channels are removed from raw. As they are pooled over the files of the session, every file
    keeps the same channels, and the channel picks of the later scripts (exclude='bads') never include them.
    drop=False: they are only marked in raw.info['bads'].

    The BAD_segment annotations follow raw through resampling, filtering, concatenation and saving: the ICA is fitted
    without them and the mne.Epochs overlapping them are dropped (unless reject_by_annotation=False). Data taken out of
    an mne object with get_data() keeps them: use bad_mask, epochs_bad_mask or overlaps_bad."""
    from pathlib import Path
    raw.set_annotations(annotations[Path(fname).name])
    if drop:
        raw.drop_channels([ch for ch in bads if ch in raw.ch_names])
        raw.info['bads'] = []
    else:
        raw.info['bads'] = list(bads)
    return raw


def check_channels(inst, train_chs, fname):
    """Raises an error when the rest data inst (raw or epochs) do not have the channels the classifiers are trained on,
    train_chs (names, in order): e.g. a rest file made with other bad channels than orig-*-raw.fif"""
    if inst.ch_names != train_chs:
        missing, extra = sorted(set(train_chs) - set(inst.ch_names)), sorted(set(inst.ch_names) - set(train_chs))
        raise RuntimeError(f"{fname}: {len(inst.ch_names)} channels, the classifiers {len(train_chs)} (missing "
                           f"{missing}, extra {extra}): it was made with other bad channels than orig-*-raw.fif, "
                           f"rerun preproc_rest.py with overwrite = True")


def epochs_bad_mask(epochs):
    """Boolean (n_epochs, n_times) of the samples of the epochs within a BAD_ annotation, for epochs made with
    reject_by_annotation=False (they keep the annotations of their raw)"""
    mask = np.zeros((len(epochs), len(epochs.times)), dtype=bool)
    # onsets relative to the event of each epoch, as epochs.times
    for i, annotations in enumerate(epochs.get_annotations_per_epoch()):
        for onset, duration, description in annotations:
            if description.upper().startswith('BAD'):
                mask[i] |= (epochs.times >= onset) & (epochs.times < onset + duration)
    return mask


# ===== classifiers and TDLM =====

def scale_samples(X, P):
    """replay_common.preprocessing.scale_samples with the percentile of the visuomotor pipeline: numpy's default
    'linear' method, as scale_samples of base.py."""
    return preprocessing.scale_samples(X, P, method='linear')


def make_l1_pipeline(n_samples, l1_lambda, class_weight='balanced', scaler='standard'):
    ''' L1 logistic regression, lambda scaled by the number of training samples: C = 1 / (l1_lambda * n_samples).
    Standardised with StandardScaler() for scaler = 'standard'; for 'scalefunc' the data are scaled beforehand by scale_samples().'''
    C_value = 1 / (l1_lambda * n_samples)
    steps = [StandardScaler()] if scaler == 'standard' else []
    return make_pipeline(*steps, LogisticRegression(penalty='l1', C=C_value, solver='liblinear', max_iter=100000, random_state=42, class_weight=class_weight))


def fit_label_pipeline(X, y, null_data, train_idx, label, l1_lambda, class_weight, scaler='standard'):
    ''' Trains a model to decode a single label vs null data (class 0). Returns the fitted pipeline.
    For scaler = 'scalefunc' the training samples and the null samples are each scaled on their own by scale_samples().'''
    P = dict(scaler=scaler)
    Xt = scale_samples(X[:, :, train_idx], P)
    null_data = scale_samples(null_data, P)
    X_enhanced = np.concatenate([Xt, null_data], axis=0)
    y_binary = (y == label).astype(int)
    y_enhanced = np.concatenate([y_binary, np.array([0]*null_data.shape[0])], axis=0)
    fitted = make_l1_pipeline(len(y_enhanced), l1_lambda, class_weight, scaler)
    fitted.fit(X_enhanced, y_enhanced)
    return fitted


def predict_rest(label_pipelines, rest_data):
    ''' Predicts on rest data using already-fitted per-label pipelines. Returns the positive class probabilities, (n_times, n_labels).'''
    preds_array = np.zeros((len(label_pipelines), rest_data.shape[1], 2))  # (n_labels, n_times, n_classes)
    for j, fitted_pipeline in enumerate(label_pipelines):
        preds_array[j] = fitted_pipeline.predict_proba(rest_data.T)
    return preds_array[:, :, 1].T


def transition_matrix(sequence, n_states=None):
    sequence = np.asarray(sequence)
    if n_states is None:
        n_states = sequence.max() + 1  # assumes states are 0..n-1
    counts = np.zeros((n_states, n_states))
    for (i, j) in zip(sequence[:-1], sequence[1:]):
        counts[i, j] += 1
    # normalize rows to get probabilities (row i -> P(next state | current state i))
    row_sums = counts.sum(axis=1, keepdims=True)
    # avoid division by zero for states that never occur
    row_sums[row_sums == 0] = 1
    T = counts / row_sums
    return T


def n_breaks_used(subject, session):
    ''' Number of individual sequence breaks averaged over, as for the real per-break curves: the first 49, or the first 45
    for the two runs that are padded with 4 missing breaks at their start.'''
    return 45 if (session, subject) in [('01', 'sub-09'), ('02', 'sub-03')] else 49
