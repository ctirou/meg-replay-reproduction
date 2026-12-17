"""TDLM with alpha control and bad samples (NaN) left out of the first GLM, and the circular-shift null."""
import numpy as np


def _shifted(probas, lag):
    """probas delayed by lag samples, zero-padded at the start (as tdlm's toeplitz)."""
    out = np.zeros_like(probas)
    out[lag:] = probas[:-lag]
    return out


def compute_1step_alpha(probas, tf, n_shuf, alpha_period=None, rng=0, max_lag=50,
                        max_true_trans=None):
    """tdlm.compute_1step with an alpha control that works for any alpha period.

    tdlm's own `alpha_freq` must be an integer number of samples that divides `max_lag`:
    it picks the confound columns with a fixed stride through the stacked design matrix,
    so any other period mixes different lags for different states (tdlm marks that code
    "TODO: Check if this does what is expected"). Here the first-stage regression for lag L
    includes, as confounds, the same states at lags L + k * alpha_period for every integer
    k != 0, each rounded to the nearest sample and kept within 1..max_lag. A period in
    samples is sfreq / alpha frequency, so 10 Hz at 100 Hz is 10, and an individual alpha
    of 9.6 Hz is 10.42, whose multiples round to 10, 21, 31, 42 samples. For an integer
    period dividing max_lag this is the same regression as tdlm's; alpha_period=None is the
    plain first stage. The second stage and the state permutations (seeded as in
    compute_1step above) are tdlm's, unchanged.

    Bad samples: a row of `probas` that contains a NaN (e.g. from MNE's
    reject_by_annotation='NaN') is a bad sample. The first-stage regression for lag L then
    uses only the times t at which probas[t] and every predictor probas[t - l] of that
    regression (lag L and its alpha confound lags) are good. No pair involves a bad sample,
    and good samples on either side of a bad segment still pair at their true distance.
    To join separate recordings, put at least max_lag NaN rows between them. Without NaN
    the result is unchanged; as in tdlm, a predictor lagged by l is zero for t < l.
    """
    import tdlm
    probas = np.asarray(probas, dtype=float)
    n_states = probas.shape[1]
    good = ~np.isnan(probas).any(axis=1)
    shifted = {}

    def lagged(lag):
        if lag not in shifted:
            shifted[lag] = _shifted(probas, lag)
        return shifted[lag]

    betas = np.full((n_states * max_lag, n_states), np.nan)
    for lag in range(1, max_lag + 1):
        lags = [lag]
        if alpha_period is not None:
            reach = int(max_lag // alpha_period) + 1
            lags += sorted({int(np.floor(lag + k * alpha_period + 0.5))
                            for k in range(-reach, reach + 1) if k != 0}
                        & set(range(1, max_lag + 1)) - {lag})
        rows = good.copy()                  # target probas[t] is good ...
        for l in lags:                      # ... and so is every predictor probas[t - l]
            rows[l:] &= good[:-l]
        X = np.hstack([lagged(l)[rows] for l in lags] + [np.ones((rows.sum(), 1))])
        coef = np.linalg.pinv(X) @ probas[rows]
        betas[np.arange(n_states) * max_lag + lag - 1] = coef[:n_states]

    stage = np.reshape(betas, [max_lag, n_states ** 2], order='F')
    perms = tdlm.utils.unique_permutations(np.arange(n_states), n_shuf,
                                        max_true_trans=max_true_trans,
                                        rng=np.random.default_rng(rng))
    tb = tf.T
    seq_fwd = np.full((len(perms), max_lag + 1), np.nan)
    seq_bkw = np.full((len(perms), max_lag + 1), np.nan)
    for i, rp in enumerate(perms):
        dm = np.vstack([tf[rp][:, rp].ravel(order='F'), tb[rp][:, rp].ravel(order='F'),
                        np.eye(n_states).ravel(order='F'),
                        np.ones((n_states, n_states)).ravel(order='F')]).T
        bbb = np.linalg.pinv(dm) @ stage.T
        seq_fwd[i, 1:], seq_bkw[i, 1:] = bbb[0], bbb[1]
    return seq_fwd, seq_bkw


def circular_shift(probas, rng):
    ''' Circularly shifts each state's time course of (n_times, n_states) probas by its own random offset.
    Rows with a NaN (samples in OSL bad segments, set by replay.py and play.py) stay where they are and NaN: only the
    good samples are shifted, through the good positions, so the null has the same bad samples as the real data (rolling
    the NaN with each state would spread them over other rows for the other states). Without NaN, the same draws as a
    plain np.roll of each state.'''
    n_times, n_states = probas.shape
    good = ~np.isnan(probas).any(axis=1)
    n_good = int(good.sum())
    if n_good == 0:
        return probas.copy()
    shifted = np.full_like(probas, np.nan)
    for i in range(n_states):
        shifted[good, i] = np.roll(probas[good, i], int(rng.integers(n_good)))
    return shifted
