import os
import os.path as op
import mne
import pandas as pd
from config import epochs_specific_tmin, path_data, path_ica, path_outputs_root, path_preprocessed, run_participants
from replay_common.ica import apply_ica
from replay_common.osl import add_bads, detect_bads_matlab
from utils import cue_upright

# bad segments and channels with detect_bads_matlab, as osl_detect_artefacts.m of the MATLAB OSL
osl_alpha = 0.05
osl_matlab_segment_len = 100 # samples at 100 Hz, the 1 s windows of the MATLAB OSL
osl_matlab_max_iter = 5
osl_matlab_max_bad_channels = 10
blink_kurtosis = 20
mains_kurtosis = 2
mains_ratio = 0.5
mains_band = (48, 50)
eog_z = 3 # z-score of the EOG correlation (MNE)
eog_min_corr = 0.3 # and minimum |r| with the EOG
ecg_ctps = 'auto' # CTPS threshold (0-1), or e.g. 0.25
remove_ecg = True # False: ECG components only reported in the table, not removed
# 'auto': fit, flag and remove the components, ICA and tables saved to path_ica
# 'manual': reuse the saved ICA and remove the components with status 'bad' in the tables edited by hand
# 'review': reuse the saved ICA (fitted and flagged as 'auto' when there is none), show the components of each file
# in one figure, click the ones to remove, Enter saves them to the table (replay_common.ica.review_ica)
# TDLM_ICA_MODE environment variable, 'manual' by default: the components reviewed by hand and saved in path_ica
ica_mode = os.getenv('TDLM_ICA_MODE', 'manual') # 'auto', 'manual' or 'review'
save_ica_figures = False # 'auto' only: review figures in path_outputs_root/ica/<participant>
plot_ica = False
overwrite = True
verbose = 'error'

ica_kwargs = dict(ica_mode=ica_mode, path_ica=path_ica, n_components=30, eog_channels=['UADC003-2901'],
                  blink_kurtosis=blink_kurtosis, mains_kurtosis=mains_kurtosis, mains_ratio=mains_ratio,
                  mains_band=mains_band, eog_z=eog_z, eog_min_corr=eog_min_corr, ecg_ctps=ecg_ctps,
                  remove_ecg=remove_ecg, plot_ica=plot_ica,sources_duration=20., n_sources_windows=3, verbose=verbose)

iir_params = dict(order=1, ftype='butter') # try order=5
specific_events_id = [11, 21, 31, 41, 51, 61, 71, 81]
cue_event_id = [10, 20, 30, 40, 50, 60, 70, 80]

path_preprocessed.mkdir(parents=True, exist_ok=True)
path_ica.mkdir(parents=True, exist_ok=True)


def make_epochs(raw_clean, events, label):
    """Get the stimulus and fixation epochs of a cleaned localizer recording.

    The fixation epochs carry an upright metadata column: True when the next image after the cue is the upright one
    of its stimulus (cue code + 1, upside down + 2). Epochs overlapping a BAD_ annotation are dropped.

    Returns:
        epochs_specific, epochs_fixation
    """
    specific_events = mne.pick_events(events, include=specific_events_id)
    cue_events = mne.pick_events(events, include=cue_event_id)
    cue_metadata = pd.DataFrame(dict(upright=cue_upright(events, cue_event_id)))
    epochs_specific = mne.Epochs(raw_clean, specific_events, event_id=specific_events_id, tmin=epochs_specific_tmin,
                                 tmax=0.6, baseline=None, on_missing='ignore', preload=True, event_repeated='drop',
                                 verbose=verbose)
    epochs_fixation = mne.Epochs(raw_clean, cue_events, event_id=cue_event_id, tmin=-0.7, tmax=0.0, baseline=None,
                                 metadata=cue_metadata, on_missing='ignore', preload=True, event_repeated='drop',
                                 verbose=verbose)
    for name, epochs in [('specific', epochs_specific), ('fixation', epochs_fixation)]:
        dropped = {i: log for i, log in enumerate(epochs.drop_log) if log and log != ('IGNORED',)}
        print(f"{label}: {len(epochs)} {name} epoch(s) kept, {len(dropped)} dropped (event index: reason) {dropped}")
    return epochs_specific, epochs_fixation


for participant in run_participants:

    epochs_fixation_list = []
    epochs_specific_list = []

    # Define filenames for the specific, fixation, and combined epochs
    specific_fname = op.join(path_preprocessed, f'{participant}_epochs_specific-epo.fif')
    fixation_fname = op.join(path_preprocessed, f'{participant}_epochs_fixation-epo.fif')

    raw_files = [f for f in os.listdir(op.join(path_data, participant, 'meg')) if f.endswith('.fif') and not f.startswith('._')]
    raw_localizer_files = sorted([f for f in raw_files if 'lci' in f])

    post_file = f'{participant}_task-rst_run-08_meg.fif'
    pre_file = f'{participant}_task-rst_run-01_meg.fif'

    bads_participant = set()
    bads_rows = []
    raws_list = []
    filt_raws = {}
    events_by_file = {}
    ica_tables = []  # one table per file, saved to <participant>_ica_components.csv
    figures_dir = path_outputs_root / 'ica' / participant if save_ica_figures else None

    for file in raw_localizer_files + [post_file, pre_file]:
        raw = mne.io.read_raw_fif(op.join(path_data, participant, 'meg', file), preload=True)
        add_bads(bads_participant, bads_rows, file, 'header', raw.info['bads']) # add bad channels from file header
        # events at the original sampling rate, before resampling can shift or merge the triggers
        events = mne.find_events(raw, stim_channel='UPPT001', min_duration=0.002, verbose=verbose)
        raw, events_by_file[file] = raw.resample(100, events=events)
        filt_raw = raw.copy().filter(l_freq=0.5, h_freq=None, method='iir', iir_params=iir_params,)
        # OSL bad segments and channels, before ICA so that it is not fitted on them
        osl_bads = detect_bads_matlab(filt_raw, segment_len=osl_matlab_segment_len, alpha=osl_alpha,
                                      max_iter=osl_matlab_max_iter, max_bad_channels=osl_matlab_max_bad_channels,
                                      label=file)
        add_bads(bads_participant, bads_rows, file, 'osl_matlab', osl_bads) # add bad channels detected by OSL
        filt_raws[file] = filt_raw

    bads = sorted(bads_participant)
    print(f"{participant}: {len(bads)} bad channel(s) over all the runs: {bads}")
    for filt_raw in filt_raws.values():
        filt_raw.info['bads'] = bads

    for file in raw_localizer_files:
        filt_raw = filt_raws[file]
        raw_clean, ica_table = apply_ica(filt_raw, label=file, path_figures=figures_dir, **ica_kwargs)
        ica_tables.append(ica_table)
        raws_list.append(raw_clean)

        epochs_specific, epochs_fixation = make_epochs(raw_clean, events_by_file[file], file)
        epochs_specific_list.append(epochs_specific)
        epochs_fixation_list.append(epochs_fixation)

    for raw in raws_list:
        raw.info['dev_head_t'] = raws_list[0].info['dev_head_t']
    # the events of each run are moved onto the concatenated timeline, saved for 02 (no find_events at 100 Hz there)
    raws, localizer_events = mne.concatenate_raws([raw.copy() for raw in raws_list],
                                                  events_list=[events_by_file[file] for file in raw_localizer_files])

    for epoch_list in [epochs_specific_list, epochs_fixation_list]:
        for epoch in epoch_list:
            epoch.info['dev_head_t'] = epoch_list[0].info['dev_head_t']

    epochs_specific = mne.concatenate_epochs(epochs_specific_list)
    epochs_fixation = mne.concatenate_epochs(epochs_fixation_list)


    ############################## RESTING STATE FILES ####################################
    ##### POST TASK REST
    filt_raw_post = filt_raws[post_file]
    raw_clean_rst_post, ica_table_post = apply_ica(filt_raw_post, label=post_file, path_figures=figures_dir, **ica_kwargs)
    ica_tables.append(ica_table_post)


    ##### PRE TASK REST
    filt_raw_pre = filt_raws[pre_file]
    raw_clean_rst_pre, ica_table_pre = apply_ica(filt_raw_pre, label=pre_file, path_figures=figures_dir, **ica_kwargs)
    ica_tables.append(ica_table_pre)

    ######################################################################################
    # Save everything
    raw_clean_path = op.join(path_preprocessed, f'{participant}_preprocessed_localizer_raws.fif')

    bads_rows.append(dict(file='all', source='saved', n_channels=len(bads), channels=';'.join(bads)))
    pd.DataFrame(bads_rows).to_csv(op.join(path_preprocessed, f'{participant}_bad_channels.csv'), index=False)
    pd.concat(ica_tables, ignore_index=True).to_csv(op.join(path_preprocessed, f'{participant}_ica_components.csv'), index=False)    # ICA components of every file (localizer runs, post and pre rest): scores, flag and status

    raws.save(raw_clean_path, overwrite=overwrite)
    epochs_specific.save(specific_fname, overwrite=overwrite)
    epochs_fixation.save(fixation_fname, overwrite=overwrite)
    raw_clean_rst_post.save(op.join(path_preprocessed, f'{participant}_preprocessed_post_rest_raw.fif'), overwrite=overwrite)
    raw_clean_rst_pre.save(op.join(path_preprocessed, f'{participant}_preprocessed_pre_rest_raw.fif'), overwrite=overwrite)
    # events found at the original sampling rate, on the timeline of the saved raws
    mne.write_events(path_preprocessed / f'{participant}_localizer-eve.fif', localizer_events, overwrite=overwrite)
    mne.write_events(path_preprocessed / f'{participant}_post_rest-eve.fif', events_by_file[post_file], overwrite=overwrite)
    mne.write_events(path_preprocessed / f'{participant}_pre_rest-eve.fif', events_by_file[pre_file], overwrite=overwrite)
