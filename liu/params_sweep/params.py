# values tested for each parameter, one parameter at a time
grid = {
    'train_time': [150, 160, 170, 180, 190, 200, 210, 220, 230, 240, 250], # ms after stimulus onset, the classifiers are trained on that time point
    'l1_lambda': [0.0005, 0.001, 0.002, 0.003, 0.004, 0.005, 0.010], #lambda value in the C parameter of the logistic regression
    'alpha_corr': [True, False], # control for alpha in the TDLM GLM of the rest and the reordered localizer or not
    'class_weight': ['balanced', None], # class_weight of the one-vs-rest classifiers
    'scaler': ['standard', 'scalefunc'], # StandardScaler in each classifier, or division by the 95th percentile of |X|
}


# training time (ms) of the classifiers while the other parameters are tested; None = the decoding time of
# 02_classifier_training.py
reference_train_time = None


def sweep_folder():
    """Get the name of the folder of the sweep results and figures, params_sweep with the decoding time of
    02_classifier_training.py as reference, params_sweep_<reference_train_time>ms otherwise."""
    return 'params_sweep' if reference_train_time is None else f'params_sweep_{reference_train_time}ms'


def reference(P):
    """Get the parameters of the analysis P (PARAMS, see config.py), kept for the parameters that are not being tested.

    train_time is reference_train_time, or 'tpeak' when it is None: P['tpeak'] when it is a time, otherwise the
    decoding time saved by 02_classifier_training.py. alpha_corr 'params' controls for alpha with P['alpha_freq'] in the
    rest and P['reordered_alpha_freq'] in the reordered localizer, as in 03_replay.py.
    """
    train_time = 'tpeak' if reference_train_time is None else reference_train_time
    return dict(train_time=train_time, l1_lambda=P['l1_lambda'], alpha_corr='params', class_weight=P['class_weight'],
                scaler=P['scaler'], solver=P['solver'],
                permutations=(P['n_shuf'], P['max_true_trans']), bad_segments=P['bad_segments'])
