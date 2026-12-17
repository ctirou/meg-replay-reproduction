import pickle
import matplotlib.pyplot as plt
import numpy as np
import tdlm
from matplotlib.backends.backend_pdf import PdfPages
from config import (load_params, participants, reordered_transitions, rest_periods, rest_transitions,
                    run_participants, run_reordered)
from replay_common.tdlm import compute_1step_alpha

# Sequenceness (TDLM) of the probabilities saved by 02_classifier_training.py (pre and post task rest) and
# 02b_reordering.py (reordered localizer): one .pkl per participant and analysis, the group .pkl and the figures.
# Each rest period (rest_periods of config.py) is the mean of its analyses, each a rest recording with its own
# transition matrix. Changing a TDLM parameter only needs this script to run again, not the classifiers

# parameters and output folders of the analysis (PARAMS, see config.py)
P, path_stats, path_outputs = load_params()

# TDLM settings, the same for the nulls (04a_null_dummy_clf.py, 04b_null_circular_shift.py), the reordered localizer
# with P['reordered_alpha_freq'] instead of P['alpha_freq']. A fixed rng gives the same state
# shuffles on every call: row i is the same permutation in every fold of the reordered localizer and in every
# analysis of a rest period, and the curves can be averaged row by row
tdlm_kwargs = {k: P[k] for k in ('n_shuf', 'max_lag', 'max_true_trans')}
tdlm_kwargs['rng'] = 42
tdlm_kwargs_rest = dict(tdlm_kwargs, alpha_period=P['alpha_freq'])
tdlm_kwargs_reord = dict(tdlm_kwargs, alpha_period=P['reordered_alpha_freq'])

rest_names = [f'{period}_rest' for period in rest_periods] # file names of the rest periods
# reordered localizer, with run_reordered: per-fold average, folds concatenated
reord_fnames = {'folds': 'group_sequenceness_reord_avg.pkl', 'concat': 'group_sequenceness_reord_concat.pkl'}
reord_names = list(reord_fnames) if run_reordered else []
# sequenceness of every participant, per analysis
fwd_all = {name: [] for name in rest_names + reord_names}
bkw_all = {name: [] for name in rest_names + reord_names}
tpeaks = {}

# one page per participant; with TDLM_SUBJS, in a separate file named after them, so the file of all participants is kept
pdf_suffix = '' if run_participants == participants else '_' + '_'.join(run_participants)
pdf_files = {name: PdfPages(path_outputs / f'sequenceness_per_participant_{name}{pdf_suffix}.pdf')
             for name in reord_names}

for participant in run_participants:
    subject_output_dir = path_outputs / participant
    subject_output_dir.mkdir(parents=True, exist_ok=True)

    ##### REST: POST TASK, AND PRE TASK AS A NEGATIVE CONTROL
    rest_tfs = rest_transitions(participant)
    for period, analyses in rest_periods.items():
        rest_name = f'{period}_rest'
        curves = []
        for analysis, recording in analyses.items():
            with np.load(path_stats / f'{participant}_probas_{recording}.npz') as data:
                proba = data['probas']
            curves.append(compute_1step_alpha(proba, rest_tfs[analysis], **tdlm_kwargs_rest))
            if analysis != rest_name:
                with open(path_stats / f'{participant}_sequenceness_{analysis}.pkl', 'wb') as f:
                    pickle.dump({'fwd': curves[-1][0], 'bkw': curves[-1][1]}, f)
        sequenceness_fwd = np.mean([fwd for fwd, _ in curves], axis=0)
        sequenceness_bkw = np.mean([bkw for _, bkw in curves], axis=0)

        # Save sequenceness results for each participant as pkl file
        with open(path_stats / f'{participant}_sequenceness_{rest_name}.pkl', 'wb') as f:
            pickle.dump({'fwd': sequenceness_fwd, 'bkw': sequenceness_bkw}, f)
        fwd_all[rest_name].append(sequenceness_fwd)
        bkw_all[rest_name].append(sequenceness_bkw)

        tdlm.plotting.plot_sequenceness(sequenceness_fwd, sequenceness_bkw, rescale=False)
        plt.savefig(subject_output_dir / f'{participant}_sequenceness_{rest_name}.png', dpi=300)
        plt.close()

    ##### REORDERED LOCALIZER
    if not run_reordered:
        continue
    with np.load(path_stats / f'{participant}_probas_reordered.npz') as data:
        probas_concat, fold_lengths = data['probas'], data['fold_lengths']
        tpeak = float(data['tpeak'])
    tpeaks[participant] = tpeak
    probas = np.split(probas_concat, np.cumsum(fold_lengths)[:-1])
    tf_reord = reordered_transitions(participant)

    ## TDLM on each held-out fold separately, then average
    sequenceness_fwd_list, sequenceness_bkw_list = zip(*[compute_1step_alpha(proba, tf_reord, **tdlm_kwargs_reord) for proba in probas])
    sequenceness_fwd_avg = np.mean(sequenceness_fwd_list, axis=0)  # (n_shuf, max_lag)
    sequenceness_bkw_avg = np.mean(sequenceness_bkw_list, axis=0)
    with open(path_stats / f'{participant}_sequenceness_reord_avg.pkl', 'wb') as f:
        pickle.dump({'fwd': sequenceness_fwd_avg, 'bkw': sequenceness_bkw_avg}, f)

    ## TDLM once on all folds concatenated
    sequenceness_fwd_concat, sequenceness_bkw_concat = compute_1step_alpha(probas_concat, tf_reord, **tdlm_kwargs_reord)
    with open(path_stats / f'{participant}_sequenceness_reord_concat.pkl', 'wb') as f:
        pickle.dump({'fwd': sequenceness_fwd_concat, 'bkw': sequenceness_bkw_concat}, f)

    ## this participant's sequenceness (png + a page per PDF)
    for name, fwd, bkw in [('folds', sequenceness_fwd_avg, sequenceness_bkw_avg),
                           ('concat', sequenceness_fwd_concat, sequenceness_bkw_concat)]:
        fwd_all[name].append(fwd)
        bkw_all[name].append(bkw)
        fig, ax = plt.subplots()
        tdlm.plotting.plot_sequenceness(fwd, bkw, ax=ax, rescale=False,
                                        title=f'{participant} sequenceness ({name}), tpeak {tpeak*1000:.0f} ms')
        fig.savefig(subject_output_dir / f'{participant}_sequenceness_{name}.png', dpi=300)
        pdf_files[name].savefig(fig)
        plt.close(fig)

for pdf in pdf_files.values():
    pdf.close()

if tpeaks:
    print('\nDecoding time per participant:', {k: f'{v*1000:.0f} ms' for k, v in tpeaks.items()})

######################################################################################
# Group results, saved and plotted only when every participant ran (not with TDLM_SUBJS)
if run_participants == participants:
    group_fnames = {**{rest_name: f'group_sequenceness_replay_{rest_name}.pkl' for rest_name in rest_names},
                    **{name: reord_fnames[name] for name in reord_names}}
    for name, fname in group_fnames.items():
        with open(path_stats / fname, 'wb') as f:
            pickle.dump({'fwd': fwd_all[name], 'bkw': bkw_all[name]}, f)

    for rest_name in rest_names:
        tdlm.plotting.plot_sequenceness(fwd_all[rest_name], bkw_all[rest_name], rescale=False)
        plt.savefig(path_outputs / f'sequenceness_all_participants_{rest_name}.png', dpi=300)
        plt.close()
    for name in reord_names:
        fig, ax = plt.subplots()
        tdlm.plotting.plot_sequenceness(fwd_all[name], bkw_all[name], ax=ax, rescale=False,
                                        title=f'sequenceness across participants ({name}, n={len(fwd_all[name])})')
        fig.savefig(path_outputs / f'group_sequenceness_{name}.png', dpi=300)
        fig.savefig(path_outputs / f'group_sequenceness_{name}.pdf')
        plt.close(fig)
else:
    print(f"Only {run_participants} ran: the group .pkl and figures are left as they were")
