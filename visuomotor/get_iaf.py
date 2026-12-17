'''
Individual alpha frequency (IAF) of every subject and session, for the custom alpha control of TDLM
(alpha = 'custom' in parameter_sweep/params.py).

For every recording (pre- and post-task rest, sequence breaks), the IAF is found in 4 steps:
  1. sensors: CTF channels of the occipital (O) and parietal (P) lobes, where resting alpha is strongest, bad channels excluded
  2. spectrum: Welch with 10-s windows (0.1 Hz steps at 100 Hz), median over windows, mean over sensors
  3. background: straight line fitted to log10 power against log10 frequency over 2-40 Hz, 7-14 Hz left out
  4. peak: the frequency between 8 and 13 Hz where power rises most above that line; it is clear if it is at least
     MIN_PEAK_RATIO times the background and not on the edge of 8-13 Hz (an edge maximum is a slope, not a peak)

The value used by the sweep (iaf, alpha_period) is the one of the pre-task rest: measured before learning, and the same
for every period of the session, so periods that are compared share the same alpha control. Without a pre-task rest
or a clear peak in it, alpha_period falls back to 10 samples. The other recordings are only there to see how much the
IAF moves within a session. Play is left out: the reordered task data are 20-sample segments joined end to end
(cut_and_reorder.py), which puts sharp lines at 5, 10, 15, 20 Hz... in its spectrum, so its 'IAF' is always 10 Hz.

Writes iaf.csv (one row per subject and session) and iaf-spectra-{session}.pdf (one panel per subject, to check every peak by eye).
'''
import numpy as np
import pandas as pd
import mne
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

from config import BIDS, SUBJS
from replay_common.utils import ensured
from utils import epochs_bad_mask

subjects = SUBJS
sessions = ['01'] # only session 01 for now, as in the sweep
verbose = 'error'
jobs = -1

data_type = 'preprocessed_for_tdlm'

WINDOW = 10            # s, length of the Welch windows: frequency steps of 1 / WINDOW Hz
FIT_RANGE = (2, 40)    # Hz, frequencies of the 1/f background fit (and of the spectrum)
FIT_EXCLUDE = (7, 14)  # Hz, left out of the fit so that the alpha peak does not pull the line up
ALPHA_BAND = (8, 13)   # Hz, where the peak is searched
MIN_PEAK_RATIO = 1.5   # a peak is clear if its power is at least 1.5 times the background power at that frequency
FALLBACK_PERIOD = 10   # samples, alpha period without an IAF (10 Hz at 100 Hz, the fixed control)
MIN_EPOCH = 2          # s, shorter break epochs are skipped (frequency steps coarser than 0.5 Hz)

recordings = ['pre', 'post', 'inter']  # pre is the one used, the others are for comparison

prep_dir = BIDS / 'derivatives' / 'preprocessed'
out_dir = ensured(BIDS / 'derivatives' / 'replay' / 'tdlm' / 'iaf')

def posterior_picks(info):
    ''' MEG channels of the occipital and parietal lobes, from the CTF name (3rd letter, e.g. MLO11, MRP23, MZO01), bad channels
    excluded (the OSL ones are already dropped from the files, info['bads'] for any still marked).'''
    meg = [info['ch_names'][i] for i in mne.pick_types(info, meg=True, ref_meg=False, exclude='bads')]
    return [ch for ch in meg if ch[2] in 'OP']

def load_recording(subject, session, recording):
    ''' Raw (pre, post) or epochs (inter: the sequence breaks, 0-4 s as in replay.py), None if the file is not there.'''
    rec_dir = prep_dir / data_type / 'meg' / subject
    fname = {'pre': f'rest-pre-{session}-raw.fif', 'post': f'rest-post-{session}-raw.fif',
             'inter': f'rest-seq-{session}-epo.fif'}[recording]
    if not (rec_dir / fname).exists():
        return None
    if recording == 'inter':
        epochs = mne.read_epochs(rec_dir / fname, verbose=verbose)
        if epochs.tmax < MIN_EPOCH:
            print(f"{subject} S{session}: break epochs end at {epochs.tmax} s, too short for a spectrum, skipped")
            return None
        epochs.crop(0, min(4, epochs.tmax))
        # breaks overlapping an OSL bad segment left out (the raws: left out by compute_psd, reject_by_annotation)
        return epochs[~epochs_bad_mask(epochs).any(axis=1)]
    return mne.io.read_raw_fif(rec_dir / fname, verbose=verbose)

def log_spectrum(inst, picks):
    ''' Frequencies and log10 power (n_freqs,) of a raw or epochs: Welch with WINDOW-s windows (the whole epoch if the epochs
    are shorter, zero-padded to the same frequency steps), median over windows and epochs (robust to artifacts), mean over sensors.'''
    n_fft = int(round(WINDOW * inst.info['sfreq']))
    n_per_seg = min(n_fft, len(inst.times))
    spectrum = inst.compute_psd(method='welch', fmin=FIT_RANGE[0], fmax=FIT_RANGE[1], picks=picks, n_fft=n_fft,
                                n_per_seg=n_per_seg, n_overlap=n_per_seg // 2, average='median', verbose=verbose)
    power, freqs = spectrum.get_data(return_freqs=True)  # (n_channels, n_freqs), or (n_epochs, n_channels, n_freqs)
    if power.ndim == 3:
        power = np.median(power, axis=0)
    return freqs, np.log10(power.mean(axis=0))

def find_peak(freqs, log_power):
    ''' IAF, peak / background power ratio, whether the peak is clear, and log10(power / background) at every frequency (n_freqs,).'''
    fit = (freqs < FIT_EXCLUDE[0]) | (freqs > FIT_EXCLUDE[1])
    coefs = np.polyfit(np.log10(freqs[fit]), log_power[fit], 1)
    above = log_power - np.polyval(coefs, np.log10(freqs))
    band = np.where((freqs >= ALPHA_BAND[0]) & (freqs <= ALPHA_BAND[1]))[0]
    ipeak = band[np.argmax(above[band])]
    ratio = 10 ** above[ipeak]
    on_edge = ipeak in (band[0], band[-1])
    return round(float(freqs[ipeak]), 2), ratio, bool(ratio >= MIN_PEAK_RATIO and not on_edge), above

def process_subject(subject):
    ''' One row per session (IAF of every recording and the alpha period used), and the spectra for the figure.'''
    rows, spectra = [], dict()
    for session in sessions:
        row = dict(subject=subject, session=session)
        spectra[session] = dict()
        sfreq = None
        for recording in recordings:
            inst = load_recording(subject, session, recording)
            if inst is None:
                row.update({f'iaf_{recording}': np.nan, f'ratio_{recording}': np.nan, f'clear_{recording}': False})
                continue
            sfreq = inst.info['sfreq']
            picks = posterior_picks(inst.info)
            freqs, log_power = log_spectrum(inst, picks)
            iaf, ratio, clear, above = find_peak(freqs, log_power)
            row.update({f'iaf_{recording}': iaf, f'ratio_{recording}': ratio, f'clear_{recording}': clear})
            if recording == 'pre':
                row['n_sensors'] = len(picks)
            spectra[session][recording] = (freqs, above, iaf, clear)
            del inst
        # value used by the sweep: pre-task rest, or the fixed 10 samples (every subject and session gets a row, so the sweep never misses one)
        if not spectra[session]:
            del spectra[session]
        if np.isnan(row['iaf_pre']):
            row.update(iaf=np.nan, alpha_period=float(FALLBACK_PERIOD), source='fallback: no pre-task rest')
        elif not row['clear_pre']:
            row.update(iaf=np.nan, alpha_period=float(FALLBACK_PERIOD), source='fallback: no clear peak')
        else:
            row.update(iaf=row['iaf_pre'], alpha_period=sfreq / row['iaf_pre'], source='pre')
        row['sfreq'] = sfreq if sfreq is not None else np.nan
        rows.append(row)
        print(f"{subject} S{session}: IAF {row['iaf']:.2f} Hz, alpha period {row['alpha_period']:.2f} samples ({row['source']})")
    return rows, spectra

def plot_spectra(spectra, session):
    ''' One panel per subject: power above the 1/f background for every recording, with the 8-13 Hz band, the clear-peak
    threshold and the IAF of the pre-task rest (solid if clear, dotted if not).'''
    subjs = [s for s in spectra if session in spectra[s]]
    if not subjs:
        return
    colors = dict(pre='k', post='#C8553D', inter='#57886C')
    ncols = min(6, len(subjs))
    nrows = int(np.ceil(len(subjs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.2 * ncols, 1.8 * nrows), sharex=True, sharey=True,
                             squeeze=False, layout='constrained')
    for ax, subject in zip(axes.flat, subjs):
        ax.axvspan(*ALPHA_BAND, color='0.92', lw=0)
        ax.axhline(np.log10(MIN_PEAK_RATIO), color='0.5', lw=.8, ls='--')
        ax.axhline(0, color='0.7', lw=.8)
        ax.set_xticks([10, 20, 30, 40])
        for recording, (freqs, above, iaf, clear) in spectra[subject][session].items():
            ax.plot(freqs, above, color=colors[recording], lw=1.2 if recording == 'pre' else .8)
            if recording == 'pre':
                ax.axvline(iaf, color='k', lw=.8, ls='-' if clear else ':')
                ax.set_title(f"{subject} {iaf:.1f} Hz" + ('' if clear else ' (no peak)'), fontsize=8)
        if 'pre' not in spectra[subject][session]:
            ax.set_title(f"{subject} (no pre-task rest)", fontsize=8)
    for ax in axes.flat[len(subjs):]:
        ax.set_visible(False)
    handles = [plt.Line2D([], [], color=c, lw=1, label=r) for r, c in colors.items()]
    handles.append(plt.Line2D([], [], color='0.5', lw=.8, ls='--', label=f'{MIN_PEAK_RATIO}x background'))
    fig.legend(handles=handles, loc='outside right center', frameon=False, fontsize=8)
    fig.supxlabel('Frequency (Hz)', fontsize=9)
    fig.supylabel('log10(power / 1/f background)', fontsize=9)
    fig.savefig(out_dir / f'iaf-spectra-{session}.pdf', dpi=150, bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    results = Parallel(n_jobs=jobs)(delayed(process_subject)(subject) for subject in subjects)
    df = pd.DataFrame([row for rows, _ in results for row in rows])
    first = ['subject', 'session', 'iaf', 'alpha_period', 'source', 'sfreq', 'n_sensors']
    df = df[first + [c for c in df.columns if c not in first]]
    df.to_csv(out_dir / 'iaf.csv', index=False)
    spectra = {subject: sp for subject, (_, sp) in zip(subjects, results)}
    for session in sessions:
        plot_spectra(spectra, session)

    # summary: how many subjects get an alpha period that differs from the fixed 10 samples once rounded
    for session, sdf in df.groupby('session'):
        ok = sdf[sdf['source'] == 'pre']
        print(f"S{session}: {len(sdf)} subjects, {len(ok)} with a clear pre-task peak, "
              f"IAF {ok['iaf'].min():.1f}-{ok['iaf'].max():.1f} Hz (median {ok['iaf'].median():.1f}), "
              f"{(np.round(ok['alpha_period']) != FALLBACK_PERIOD).sum()} rounded periods differ from {FALLBACK_PERIOD} samples, "
              f"fallbacks: {sdf.loc[sdf['source'] != 'pre', 'subject'].tolist()}")
