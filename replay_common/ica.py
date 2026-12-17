"""ICA artifact removal (FastICA, automatic flagging of blink, mains, EOG and ECG components, optional manual
review), used for the Liu and visuomotor datasets."""
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import warnings
from mne.preprocessing import ICA
from scipy import signal
from scipy import stats


def review_ica(ica, filt_raw, ica_table, label, table_file, window=10., n_cols=6):
    """Show every component of ica in one figure, get the ones marked bad and save them to table_file.

    Each tile shows the topography of a component, window s of its time course (bad segments left blank) and its
    scores in ica_table. The components with status 'bad' in ica_table start marked bad, with a red frame.
    Click: mark bad or good. Right-click: properties of the component (mne plot_properties). Left and right arrows:
    move the time course by window s. Enter, or closing the figure: save and return. Escape: stop without saving.

    The status of every component is written to ica_table (in place) and table_file. status_description keeps the
    description of the automatic flag of a component marked bad, and notes the components whose status differs from
    their flag.

    Returns:
        Sorted list of the components marked bad
    """
    sfreq = filt_raw.info['sfreq']
    sources = ica.get_sources(filt_raw).get_data(reject_by_annotation='NaN')
    # same vertical scale for every window of a component
    limits = np.nanpercentile(np.abs(sources), 99.9, axis=1) * 1.2
    window_samples = int(window * sfreq)
    n_components = ica.n_components_
    n_rows = int(np.ceil(n_components / n_cols))
    rows = ica_table.set_index('component')
    bad = set(rows.index[rows.status.str.strip().str.lower() == 'bad'])
    state = dict(start=0, abort=False)
    detail_figs = []

    fig = plt.figure(figsize=(19, 10.5))
    grid = fig.add_gridspec(n_rows, 2 * n_cols, width_ratios=[1, 2.6] * n_cols, wspace=0.08, hspace=0.45,
                            left=0.01, right=0.99, top=0.91, bottom=0.03)
    topographies = ica.get_components()
    axes_component, lines, titles = {}, [], []
    for c in range(n_components):
        row, col = divmod(c, n_cols)
        ax_topo = fig.add_subplot(grid[row, 2 * col])
        ax_time = fig.add_subplot(grid[row, 2 * col + 1])
        mne.viz.plot_topomap(topographies[:, c], ica.info, axes=ax_topo, show=False, contours=0, sensors=False)
        lines.append(ax_time.plot(np.arange(window_samples) / sfreq, sources[c, :window_samples], lw=0.5,
                                  color='k')[0])
        ax_time.set(xlim=(0, window), ylim=(-limits[c], limits[c]), xticks=[], yticks=[])
        scores = rows.loc[c]
        titles.append(ax_time.set_title(f"{c}  k {scores['kurtosis']:.1f}  eog {scores['eog_corr']:.2f}  "
                                        f"ecg {scores['ecg_ctps']:.2f}  mains {scores['mains_ratio']:.0%}  "
                                        f"{scores['flag']}", fontsize=7, loc='left'))
        axes_component[ax_topo] = axes_component[ax_time] = c

    def draw_status():
        for ax, c in axes_component.items():
            color, width = ('red', 2.5) if c in bad else ('0.8', 0.8)
            for spine in ax.spines.values():
                spine.set(visible=True, color=color, linewidth=width)
            titles[c].set_color('red' if c in bad else 'k')
        t0 = state['start'] / sfreq
        fig.suptitle(f"{label}: {len(bad)} bad {sorted(bad)}, time course {t0:.0f}-{t0 + window:.0f} s of "
                     f"{filt_raw.times[-1]:.0f} s\nclick: bad / good   right-click: properties   "
                     f"left / right: move {window:g} s   Enter: save   Escape: stop without saving", fontsize=10)
        fig.canvas.draw_idle()

    def on_click(event):
        c = axes_component.get(event.inaxes)
        if c is None:
            return
        if event.button == 1:
            bad.symmetric_difference_update({c})
            draw_status()
        elif event.button == 3:
            detail_figs.extend(ica.plot_properties(filt_raw, picks=[c], show=False, verbose='error'))
            detail_figs[-1].show()

    def on_key(event):
        if event.key in ('left', 'right'):
            step = window_samples if event.key == 'right' else -window_samples
            state['start'] = int(np.clip(state['start'] + step, 0, sources.shape[1] - window_samples))
            for c, line in enumerate(lines):
                line.set_ydata(sources[c, state['start']:state['start'] + window_samples])
            draw_status()
        elif event.key in ('enter', 'escape'):
            state['abort'] = event.key == 'escape'
            plt.close(fig)

    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.canvas.mpl_connect('key_press_event', on_key)
    draw_status()
    plt.show(block=True)
    for detail_fig in detail_figs:
        plt.close(detail_fig)
    if state['abort']:
        raise SystemExit(f"ICA review stopped at {label}: its table is unchanged")

    excluded = sorted(int(c) for c in bad)
    descriptions = []
    for c, flag, description in zip(ica_table.component, ica_table.flag, ica_table.status_description):
        if c in bad and flag:
            # the description of the automatic flag, "<flag>: <criterion>"
            descriptions.append(description if description.startswith(f'{flag}: ') else f'{flag}: manual review')
        elif c in bad:
            descriptions.append('manual review')
        elif flag:
            descriptions.append(f'manual review: {flag} flag kept good')
        else:
            descriptions.append('')
    ica_table['status'] = np.where(ica_table.component.isin(excluded), 'bad', 'good')
    ica_table['status_description'] = descriptions
    ica_table.drop(columns='file', errors='ignore').to_csv(table_file, sep='\t', index=False)
    return excluded


def apply_ica(filt_raw, label='', ica_mode='auto', path_ica=None, path_figures=None, raw=None,
              n_components=30, eog_channels=None, blink_kurtosis=20, mains_kurtosis=2, mains_ratio=0.5,
              mains_band=(48, 50), eog_z=3, eog_min_corr=0.3, ecg_ctps='auto', remove_ecg=True, plot_ica=False,
              sources_duration=20., n_sources_windows=3, plot_sources=True, verbose='error'):
    """ICA of filt_raw, then removal of the artifact components. Returns the cleaned raw (a copy, filt_raw is left
    unchanged) and a table of the components.
    raw:               if given, the ICA is fitted on filt_raw (e.g. 1 Hz high-passed) but applied to a copy of raw
                       (e.g. 0.5 Hz high-passed), which is what is returned (visuomotor dataset). If None, filt_raw is
                       cleaned and returned (Liu dataset)
    eog_channels:      the EOG / eye-tracker channels the components are correlated with, e.g. ('UADC003-2901',) for
                       the Liu dataset, ('UADC010-2800', 'UADC011-2800') for the visuomotor dataset. No ECG channel in
                       either dataset: MNE builds a synthetic ECG from the MEG channels
    plot_sources:      with path_figures, also save the time courses of the components (Liu pipeline)
    ica_mode='auto':   fits the ICA, flags blink, mains, EOG and ECG components and removes them. With path_ica, the
                       ICA and its table are saved to path_ica (<label>-ica.fif, <label>_ica_components.tsv), and the
                       review figures to path_figures if given: topographies of all components, properties of the
                       flagged ones, and the time courses of all components in n_sources_windows windows of
                       sources_duration s spread over the recording
    ica_mode='manual': loads the ICA and the table saved by 'auto' and removes the components with status 'bad' in
                       the table, edited by hand (the flagging parameters are then ignored)
    ica_mode='review': loads the ICA and the table of path_ica, or fits and flags them as 'auto' when they are not
                       saved yet, then shows the components for review (review_ica) and removes the components marked
                       bad, saved to the table for 'manual'"""
    if ica_mode not in ('auto', 'manual', 'review'):
        raise ValueError(f"ica_mode must be 'auto', 'manual' or 'review', not {ica_mode!r}")
    if ica_mode != 'auto' and path_ica is None:
        raise ValueError(f"ica_mode = {ica_mode!r} needs path_ica")
    to_clean = filt_raw if raw is None else raw
    stem = label.replace('_meg.fif', '')
    ica_file = path_ica / f'{stem}-ica.fif' if path_ica is not None else None
    table_file = path_ica / f'{stem}_ica_components.tsv' if path_ica is not None else None

    if ica_mode == 'manual' or (ica_mode == 'review' and ica_file.exists()):
        ica = mne.preprocessing.read_ica(ica_file, verbose=verbose)
        # the ICA must have been fitted on the same channels and good samples, i.e. with the same OSL detection.
        # The ICA is fitted on the MEG channels and on the EEG channels if any (the 2 EEG channels of the visuomotor
        # dataset, EEG063/EEG064-2800; the Liu recordings have none), never on the reference MEG channels
        good_meg = [filt_raw.ch_names[i] for i in mne.pick_types(filt_raw.info, meg=True, eeg=True, ref_meg=False,
                                                                 exclude='bads')]
        n_good_samples = filt_raw.get_data(picks=[0], reject_by_annotation='omit').shape[1]
        if ica.ch_names != good_meg or ica.n_samples_ != n_good_samples:
            raise RuntimeError(f"{label}: the ICA was fitted on other channels or samples than the current bad channels "
                               f"and segments, run ica_mode = 'auto' again")
        ica_table = pd.read_csv(table_file, sep='\t', keep_default_na=False)
        ica_table.insert(0, 'file', label)
        ica.exclude = ica_table.component[ica_table.status.str.strip().str.lower() == 'bad'].tolist()
        if ica_mode == 'review':
            ica.exclude = review_ica(ica, filt_raw, ica_table, label, table_file)
        print(f"{label}: {len(ica.exclude)} component(s) removed {ica.exclude} ({ica_mode})")
        return ica.apply(to_clean.copy(), verbose=verbose), ica_table

    # a table whose status was edited by hand is not overwritten
    if table_file is not None and table_file.exists():
        saved = pd.read_csv(table_file, sep='\t', keep_default_na=False)
        if (saved.status.str.strip().str.lower() != np.where(saved.flag != '', 'bad', 'good')).any():
            raise RuntimeError(f"{table_file} was edited by hand: use ica_mode = 'manual' or 'review', or delete it to "
                               f"refit")

    ica = ICA(n_components=n_components, method='fastica', fit_params=dict(algorithm='deflation', fun='cube'),
              random_state=97, max_iter=1000)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        ica.fit(filt_raw, verbose=verbose)
    # with the deflation approach, one warning per component that did not converge
    n_not_converged = sum('converge' in str(w.message).lower() for w in caught)
    if n_not_converged:
        print(f"    WARNING: {label}: {n_not_converged} ICA component(s) did not converge")

    sources = ica.get_sources(filt_raw).get_data(reject_by_annotation='omit', verbose=verbose)  # bad segments left out
    kurtosis = stats.kurtosis(sources, axis=1, fisher=False)
    freqs, psd = signal.welch(sources, fs=filt_raw.info['sfreq'], nperseg=int(2 * filt_raw.info['sfreq']))
    in_band = (freqs >= mains_band[0]) & (freqs <= mains_band[1])
    ratio = psd[:, in_band].sum(axis=1) / psd[:, freqs > 0].sum(axis=1)

    # EOG: z-scored correlation > eog_z (MNE) AND |r| > eog_min_corr
    if not eog_channels:
        raise ValueError('apply_ica needs the eog_channels of the dataset')
    eog_indices, eog_scores = ica.find_bads_eog(filt_raw, ch_name=list(eog_channels), threshold=eog_z,
                                                measure='zscore', verbose=verbose)
    eog_scores = np.abs(np.atleast_2d(eog_scores)).max(axis=0)  # |r|, max over the EOG channels

    # ECG: cross-trial phase statistic (0-1); measure= is ignored with ctps
    ecg_indices, ecg_scores = ica.find_bads_ecg(filt_raw, method='ctps', threshold=ecg_ctps, verbose=verbose)

    if plot_ica:
        ica.plot_components()
        ica.plot_sources(filt_raw, show_scrollbars=True)
        plt.show()

    # Decide what to exclude
    rows = []
    for c in range(ica.n_components_):
        if kurtosis[c] > blink_kurtosis:
            flag, description = 'blink', f'kurtosis {kurtosis[c]:.1f} > {blink_kurtosis:g}'
        elif kurtosis[c] < mains_kurtosis and ratio[c] > mains_ratio:
            flag, description = 'mains', (f'kurtosis {kurtosis[c]:.2f} < {mains_kurtosis:g} and {100 * ratio[c]:.0f}% '
                                          f'of the power in {mains_band[0]:g}-{mains_band[1]:g} Hz')
        elif c in eog_indices and eog_scores[c] > eog_min_corr:
            flag, description = 'eog', f'|r| with the EOG {eog_scores[c]:.2f} > {eog_min_corr:g} (z > {eog_z:g})'
        elif remove_ecg and c in ecg_indices:
            flag, description = 'ecg', f'CTPS {ecg_scores[c]:.2f} (threshold {ecg_ctps})'
        else:
            flag, description = '', ''
        rows.append(dict(file=label, component=c, kurtosis=kurtosis[c], mains_ratio=ratio[c],
                         eog_corr=eog_scores[c], eog_outlier=c in eog_indices,
                         ecg_ctps=ecg_scores[c], ecg_outlier=c in ecg_indices,
                         flag=flag, status='bad' if flag else 'good',
                         status_description=f'{flag}: {description}' if flag else '',
                         fit_not_converged=n_not_converged))
    ica_table = pd.DataFrame(rows).round(3)
    ica.exclude = ica_table.component[ica_table.status == 'bad'].tolist()
    print(f"{label}: {len(ica.exclude)} component(s) removed {ica.exclude} "
          f"({', '.join(ica_table.flag[ica_table.flag != ''])})")

    # save the ICA and its table, for a manual review (ica_mode = 'manual')
    if path_ica is not None:
        path_ica.mkdir(parents=True, exist_ok=True)
        ica.save(ica_file, overwrite=True, verbose=verbose)
        ica_table.drop(columns='file').to_csv(table_file, sep='\t', index=False)
    if path_figures is not None:
        path_figures.mkdir(parents=True, exist_ok=True)
        figs = ica.plot_components(show=False)
        for i, fig in enumerate(figs if isinstance(figs, list) else [figs]):
            fig.savefig(path_figures / f'{stem}_components_{i + 1}.png', dpi=100)
            plt.close(fig)
        to_review = ica_table.component[(ica_table.flag != '') | ica_table.eog_outlier | ica_table.ecg_outlier].tolist()
        for c, fig in zip(to_review, ica.plot_properties(filt_raw, picks=to_review, show=False, verbose=verbose)
                          if to_review else []):
            fig.savefig(path_figures / f'{stem}_component_{c:02d}.png', dpi=100)
            plt.close(fig)
    if path_figures is not None and plot_sources:
        # the Qt browser cannot be saved to a file, and the browser shows at most 20 sources at once
        starts = np.linspace(0, max(filt_raw.times[-1] - sources_duration, 0), n_sources_windows)
        pages = np.array_split(np.arange(ica.n_components_), int(np.ceil(ica.n_components_ / 20)))
        # only the ICA channels: the EOG channel, out of the scale of the browser, would cover the sources
        meg_raw = filt_raw.copy().pick(ica.ch_names, verbose=verbose)
        with mne.viz.use_browser_backend('matplotlib'), mne.use_log_level(verbose):
            for start in starts:
                for picks in pages:
                    fig = ica.plot_sources(meg_raw, picks=picks, start=start, stop=start + sources_duration,
                                           show_scrollbars=False, show=False)
                    fig.set_size_inches(16, 12)
                    fig.savefig(path_figures / f'{stem}_sources_{start:.0f}s_ICA{picks[0]:02d}-{picks[-1]:02d}.png',
                                dpi=100)
                    plt.close(fig)

    if ica_mode == 'review':
        ica.exclude = review_ica(ica, filt_raw, ica_table, label, table_file)
    raw_clean = ica.apply(to_clean.copy(), verbose=verbose)
    return raw_clean, ica_table
