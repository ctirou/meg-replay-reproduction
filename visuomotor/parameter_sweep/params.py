"""Parameters of the sweeps: the values tested (grid) and the reference values (ref); the best grid search combination
(get_best_params) and the alpha period of the alpha control (get_alpha_period).
"""
import numpy as np
# values tested for each parameter, one parameter at a time
grid = {
    'train_time': [150, 160, 170, 180, 190, 200, 210, 220, 230, 240, 250], # ms after stimulus onset, the classifiers are trained on that time point
    'l1_lambda': [0.0005, 0.001, 0.002, 0.003, 0.004, 0.005, 0.010], # lambda value of the C parameter in the logistic regression 
    'alpha': [None, 10, 'custom', 'period'], # alpha control of the TDLM GLM: none, 10 samples (10 Hz at 100 Hz), the period of the subject's IAF
                                             # in the pre-task rest for every period ('custom'), or of the IAF of each period itself ('period'), from iaf.csv of get_iaf.py
    'class_weight': ['balanced', None], # class_weight of the logistic regression
    'scaler': ['standard', 'scalefunc'], # StandardScaler() in the pipeline, or scale_samples() of utils.py (each data set divided by its 95th percentile of |X|, no StandardScaler)
}

# parameters of replay.py, kept for the parameters that are not being tested
# train_time 'best' is the peak decoding time point of the subject between 0 and 200 ms
ref = dict(train_time='best', l1_lambda=0.003, alpha=10, class_weight='balanced', scaler='standard')

def get_alpha_period(alpha, subject, session, period=None):
    ''' Alpha period in samples for compute_1step_alpha, from iaf.csv (written by get_iaf.py):
    None (no alpha control) or a number of samples: returned as is
    'custom': the period of the IAF of the pre-task rest, the same for every period (10 samples without a clear pre-task IAF)
    'period': the period of the IAF of that period itself (pre, post or inter); the 'custom' value for play, which has
              no IAF of its own (see get_iaf.py), and where the period has no clear IAF.'''
    if alpha not in ('custom', 'period'):
        return alpha
    import pandas as pd
    from config import BIDS
    iaf = pd.read_csv(BIDS / 'derivatives' / 'replay' / 'tdlm' / 'iaf' / 'iaf.csv', dtype={'session': str})
    row = iaf[(iaf['subject'] == subject) & (iaf['session'] == session)]
    if len(row) != 1:
        raise ValueError(f"no alpha period for {subject} session {session} in iaf.csv, run get_iaf.py")
    row = row.iloc[0]
    if alpha == 'period' and f'clear_{period}' in row.index and row[f'clear_{period}'] == True:
        return float(row['sfreq'] / row[f'iaf_{period}'])
    return float(row['alpha_period'])

def get_best_params(session='01'):
    ''' Parameters of the grid search combination with the largest significant |sequenceness| on the play data
    (grid_search-<session>.csv, written by grid_search.py collect), converted back to the values of grid:
    dict(l1_lambda, class_weight, scaler, alpha). The training time is not part of it (grid_search.py
    trains every classifier on the peak decoding time point of each subject).'''
    import pandas as pd
    from config import BIDS
    grid_df = pd.read_csv(BIDS / 'derivatives' / 'replay' / 'tdlm' / 'parameter_sweep' / 'group' / f'grid_search-{session}.csv',
                          dtype={'alpha': str, 'class_weight': str}, keep_default_na=False, na_values=[''])
    sig = grid_df.dropna(subset=['lag_ms'])
    if not len(sig):
        raise ValueError(f"no combination of grid_search-{session}.csv with a significant lag")
    best = sig.loc[sig['sequenceness'].abs().idxmax()]
    alpha = best['alpha']
    if alpha == 'none':
        alpha = None
    elif alpha not in ('custom', 'period'):
        alpha = float(alpha) # a number of samples
    params = dict(l1_lambda=float(best['l1_lambda']), class_weight=None if best['class_weight'] == 'none' else best['class_weight'],
                  scaler=best['scaler'], alpha=alpha)
    print(f"Best grid search parameters: {params}, peak {best['sequenceness']:+.4f} at {best['lag_ms']:g} ms on play")
    return params

def alpha_to_npz(alpha_period):
    ''' Alpha period as saved in the probas .npz files: a float, NaN for no alpha control (read back with alpha_from_npz).'''
    return np.nan if alpha_period is None else float(alpha_period)

def alpha_from_npz(value):
    ''' Alpha period from a probas .npz file: None for NaN (no alpha control), else a number of samples.'''
    value = float(value)
    return None if np.isnan(value) else value
