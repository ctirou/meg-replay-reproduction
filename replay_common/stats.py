"""Group statistics: sign-flip permutation tests over lags, null distributions, decoding cluster tests and
state-permutation cluster tests of training time x lag matrices."""
import numpy as np
import pickle
from mne.stats import permutation_cluster_1samp_test
from scipy import ndimage
from scipy import stats


N_PERMS = 10000


ALPHA = 0.05


def _t_per_lag(sx):
    n = np.isfinite(sx).sum(axis=0)  # participants with a value, lag by lag
    mean = np.nanmean(sx, axis=0)
    se = np.nanstd(sx, axis=0, ddof=1) / np.sqrt(n)
    with np.errstate(invalid='ignore', divide='ignore'):
        t = np.where(se > 0, mean / se, np.nan)
    return mean, se, t


def _sign_flip_t(sx, n_perms, rng):
    """(n_perms, n_lags) t values under random sign flips of whole participants.

    The standard error is recomputed for every flip: flipping changes the mean and hence the deviations around it (the
    sum of squares is unchanged), and keeping the observed standard error makes the max-t and cluster tests liberal."""
    x = np.nan_to_num(sx)  # missing values contribute nothing, n counts the participants with a value
    n = np.isfinite(sx).sum(axis=0)
    flips = rng.integers(0, 2, size=(n_perms, sx.shape[0])).astype(float) * 2 - 1
    with np.errstate(invalid='ignore', divide='ignore'):
        perm_mean = (flips @ x) / n
        perm_var = (np.sum(x ** 2, axis=0) - n * perm_mean ** 2) / (n - 1)
        return np.where(perm_var > 0, perm_mean / np.sqrt(perm_var / n), np.nan)


def _clusters(t, thresh):
    """[(first_lag, last_lag, signed mass)] of runs of supra-threshold lags of one sign."""
    sig = np.isfinite(t) & (np.abs(t) > thresh)
    out, i = [], 0
    while i < sig.size:
        if not sig[i]:
            i += 1
            continue
        j, sign = i, np.sign(t[i])
        while j + 1 < sig.size and sig[j + 1] and np.sign(t[j + 1]) == sign:
            j += 1
        out.append((i, j, float(np.sum(t[i:j + 1]))))
        i = j + 1
    return out


def clusters(t, supra, structure):
    out = []
    for sign in (1, -1):
        labels, n = ndimage.label(supra & (sign * t > 0), structure=structure)
        out += [(labels == k, t[labels == k].sum()) for k in range(1, n + 1)]
    return out


def signflip_maxt(sx, n_perms=N_PERMS, rng=0):
    """Run a two-sided max-t sign-flip test across participants.

    Args:
        sx: (n_participants, n_lags) curves.

    Returns:
        dict with the family-wise p value, the observed maximum |t|, the critical |t|, the per-lag threshold in
        sequenceness units (critical |t| times the standard error of the lag), and the mean, se and t per lag.
    """
    rng = np.random.default_rng(rng)
    sx = np.asarray(sx, dtype=float)
    mean, se, t = _t_per_lag(sx)
    valid = np.isfinite(t)
    if not valid.any():
        return dict(pvalue=np.nan, t_obs=np.nan, t_crit=np.nan,
                    threshold=np.full(sx.shape[1], np.nan), mean=mean, se=se, t=t)
    t_obs = np.nanmax(np.abs(t[valid]))
    t_perm = _sign_flip_t(sx, n_perms, rng)
    t_perm[:, ~valid] = np.nan
    t_max = np.nanmax(np.abs(t_perm), axis=1)
    pvalue = (np.count_nonzero(t_max >= t_obs) + 1) / (n_perms + 1)
    t_crit = float(np.quantile(t_max, 1 - ALPHA))
    return dict(pvalue=float(pvalue), t_obs=float(t_obs), t_crit=t_crit,
                threshold=t_crit * se, mean=mean, se=se, t=t)


def cluster_signflip(sx, n_perms=N_PERMS, rng=0, t_thresh=None):
    """Cluster-mass sign-flip test over lags.

    Clusters are runs of adjacent lags whose |t| exceeds the cluster-forming threshold and
    whose t values share a sign. Each cluster's mass is compared with the distribution of
    the largest |mass| found under random sign flips, which controls the family-wise error
    over lags.

    Returns (clusters, null_max_mass, t_thresh); each cluster is a dict with the first and
    last lag index, its mass and its p value.
    """
    rng = np.random.default_rng(rng)
    sx = np.asarray(sx, dtype=float)
    n = sx.shape[0]
    _, se, t = _t_per_lag(sx)
    if t_thresh is None:
        t_thresh = float(stats.t.ppf(1 - ALPHA / 2, n - 1))
    observed = _clusters(t, t_thresh)
    t_perm = _sign_flip_t(sx, n_perms, rng)
    t_perm[:, ~np.isfinite(t)] = np.nan
    null = np.array([max((abs(m) for _, _, m in _clusters(t_perm[b], t_thresh)), default=0.0)
                    for b in range(n_perms)])
    out = [dict(first=int(a), last=int(b), mass=mass,
                pvalue=float((np.count_nonzero(null >= abs(mass)) + 1) / (n_perms + 1)))
        for a, b, mass in observed]
    return out, null, t_thresh


def summarise(stats_out, name, sfreq=100):
    """Format one line per direction: max-t p value, best cluster p value and significant clusters."""
    lines = []
    for direction, s in stats_out.items():
        sig = [c for c in s['clusters'] if c['pvalue'] < ALPHA]
        best = min((c['pvalue'] for c in s['clusters']), default=np.nan)
        spans = ', '.join(f"{c['first'] * 1000 / sfreq:.0f}-{c['last'] * 1000 / sfreq:.0f} ms "
                          f"(p={c['pvalue']:.4f})" for c in sig) or 'none'
        lines.append(f'  {name:20s} {direction:8s} max-t p = {s["maxt"]["pvalue"]:.4f}   '
                     f'best cluster p = {best:.4f}   significant clusters: {spans}')
    return '\n'.join(lines)


def signflip_thresholds(s, units='sequenceness'):
    """One text line with the thresholds of both sign-flip tests of stats_out entry s (contrast_stats output):
    max-t critical |t| (and observed max |t|), cluster-forming |t|, and the max-t threshold in data units
    (t_crit times the standard error, which varies over lags, hence its range)."""
    m = s['maxt']
    thr = m['threshold'][np.isfinite(m['threshold'])]
    rng = f"{thr.min():.4f}-{thr.max():.4f}" if thr.size else 'nan'
    return (f"  sign-flip: max-t t_crit {m['t_crit']:.3f} (t_obs {m['t_obs']:.3f}), "
            f"cluster-forming |t| > {s['t_thresh']:.3f}, max-t threshold in {units} {rng} over lags")


def save_null(fname, draws):
    ''' Saves the sequenceness of every null draw as {'fwd', 'bkw'}, each (n_draws, max_lag + 1), with the real transition
    matrix only: no state shuffles, as nothing is de-biased. float32 to keep files small.'''
    fwd, bkw = zip(*draws)
    with open(fname, 'wb') as f:
        pickle.dump(dict(fwd=np.array(fwd, dtype=np.float32), bkw=np.array(bkw, dtype=np.float32)), f)


def load_null(fnames):
    """Stacks the null curves saved by stats_dummy.py / stats_circular.py, not de-biased.

    fnames : one pickle per participant, holding {'fwd', 'bkw'}, each (n_null, n_lags) with the
             real transition matrix only (sequence breaks already averaged over breaks); files of
             the previous raw format, (n_null, 1 + n_shuf, n_lags), give the same curves from their
             row 0. Missing files are skipped.
    Returns (fwd, bkw), each (n_found, n_null, n_lags), or None if no file was found.
    """
    fwd, bkw = [], []
    for fname in fnames:
        if not fname.exists():
            continue
        with open(fname, 'rb') as f:
            null = pickle.load(f)
        assert isinstance(null, dict), f'{fname} is in the old de-biased format, rerun its null script'
        nf, nb = (np.asarray(null[k], dtype=float) for k in ['fwd', 'bkw'])
        if nf.ndim == 3:  # previous raw format: row 0 is the real transition matrix
            nf, nb = nf[:, 0], nb[:, 0]
        fwd.append(nf)
        bkw.append(nb)
    if not fwd:
        return None
    n_null = min(len(x) for x in fwd)  # same number of null draws for everyone
    return np.array([x[:n_null] for x in fwd]), np.array([x[:n_null] for x in bkw])


def null_thresh(fwd, bkw, q=0.95):
    """Get the q-quantile of the max |group mean fwd - bkw| over lags, lag 0 excluded.

    The k-th null draw is averaged across participants, whose draws are independent.

    Args:
        fwd, bkw: (n_participants, n_null, n_lags), as returned by load_null.
    """
    group = np.nanmean(fwd - bkw, axis=0)
    return np.quantile(np.nanmax(np.abs(group[:, 1:]), axis=-1), q)


def decod_stats(X, jobs):
    """Get the cluster permutation p value of every time point of X (n_participants, n_times) against 0.

    Time points outside any cluster get p = 1.
    """
    X = np.asarray(X, dtype=np.float64)
    _, clusters, p_values, _ = permutation_cluster_1samp_test(
        X, out_type="mask", n_permutations=2**12, n_jobs=jobs, verbose=False)
    p_values_ = np.ones_like(X[0]).T
    for cluster, pval in zip(clusters, p_values):
        p_values_[cluster] = pval
    return np.squeeze(p_values_)


def contiguous_regions(condition):
    """Get the (start, end) index pairs of the runs of True in a boolean array, end excluded."""
    d = np.diff(condition.astype(int))
    starts = np.where(d == 1)[0] + 1
    ends = np.where(d == -1)[0] + 1
    if condition[0]:
        starts = np.r_[0, starts]
    if condition[-1]:
        ends = np.r_[ends, condition.size]
    return zip(starts, ends)


def p_max_over_axis(A, axis, eps):
    """Rows whose max over `axis` of A is >= the cell (the row itself included), / n_rows, for every row and cell.
    Values within eps are ties, counted in favour of the cell, as in the cell-wise p."""
    n = len(A)
    Al = np.moveaxis(A, axis, -1)
    shape = Al.shape
    Al = Al.reshape(n, -1, shape[-1])
    M = np.sort(Al.max(-1), axis=0)                                     # (n_rows, other cells), sorted over rows
    P = np.empty(Al.shape)
    for k in range(Al.shape[1]):
        P[:, k] = n - np.searchsorted(M[:, k], Al[:, k] - eps, side='left')
    return np.moveaxis((P / n).reshape(shape), -1, axis)


def state_perm_seq_cluster_stats(X, p_thresh=0.05, cluster_threshold='perm', lag_axis=-1, tol=1e-9):
    """Cluster-based state-permutation test on the group-mean sequenceness across subjects (so the 'maxlag' rule is
    exactly the 95th percentile of the peak over lags used for the dots in plot_play.py, plot_replay.py and
    plot_train_time.py).

    X: (n_subjects, n_perms, *dims). Row 0 of the permutation axis is the real transition matrix, the other rows its
    state permutations (the same permutation in a given row for every subject).

    1. Rows that reproduce the real structure or its reverse (values equal to +-row 0 for every subject) are removed:
    they are not draws from the null.
    2. Group mean across subjects at every cell, for every row.
    3. Cell-wise p of every row: (1 + rows with |mean| larger than its own) / n_perms. Values within `tol` are ties,
    counted in favour of the row, so that mirrored structures (fwd - bwd exactly opposite) tie despite rounding errors.
    4. Suprathreshold cells, with the same rule for every row:
    'perm'    cell-wise p <= p_thresh (the uncorrected state-permutation test);
    'maxlag'  p corrected over lags <= p_thresh: |mean| is compared with the max over lags of |mean| of every row, at
                the same position on the other axes (for a training time x lag map: per training time). This is the
                Kurth-Nelson / Liu threshold (95th percentile of the peak over lags).
    5. Positive and negative clusters of edge-adjacent suprathreshold cells; mass = sum of mean sequenceness.
    6. Every real cluster is tested against the max |cluster mass| of every row, the real one included (FWER over cells).

    lag_axis: axis of the lags within dims (only used by cluster_threshold='maxlag').

    Returns a dict:
        mean         group-mean sequenceness of the real structure (dims)
        p_cell       cell-wise permutation p of the real structure (dims), uncorrected
        p_maxlag     the same, corrected over lags (dims; only with cluster_threshold='maxlag', else None)
        supra        suprathreshold cells of the real structure (dims): the cells clusters are made of (plot these as
                    the dots, so that every cluster cell has one)
        p_cluster    p of the cluster each cell belongs to, 1 outside clusters (dims)
        clusters     [(mask, mass, p)] for every real cluster
        null         max |cluster mass| of every row
        n_perms      number of rows used (real included); smallest possible p = 1 / n_perms
        removed      indices of the rows removed in step 1
    """
    import warnings
    import numpy as np
    from scipy import ndimage

    def group_mean(X):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)  # all-nan cells (e.g. lag 0)
            m = np.nanmean(X, axis=0)
        return np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)

    def clusters(m, supra, structure):
        out = []
        for sign in (1, -1):
            labels, n = ndimage.label(supra & (sign * m > 0), structure=structure)
            out += [(labels == k, m[labels == k].sum()) for k in range(1, n + 1)]
        return out

    def p_max_over_axis(A, axis, eps):
        """Rows whose max over `axis` of A is >= the cell (the row itself included), / n_rows, for every row and cell.
        Values within eps are ties, counted in favour of the cell, as in the cell-wise p."""
        n = len(A)
        Al = np.moveaxis(A, axis, -1)
        shape = Al.shape
        Al = Al.reshape(n, -1, shape[-1])
        M = np.sort(Al.max(-1), axis=0)                                     # (n_rows, other cells), sorted over rows
        P = np.empty(Al.shape)
        for k in range(Al.shape[1]):
            P[:, k] = n - np.searchsorted(M[:, k], Al[:, k] - eps, side='left')
        return np.moveaxis((P / n).reshape(shape), -1, axis)

    X = np.asarray(X, dtype=float)
    real = X[:, 0]
    scale = np.nanmax(np.abs(real)) or 1.0
    removed = [i for i in range(1, X.shape[1])
               if any(np.allclose(X[:, i], s * real, rtol=0, atol=tol * scale, equal_nan=True) for s in (1, -1))]
    X = np.delete(X, removed, axis=1)
    n_perms = X.shape[1]

    M = group_mean(X)                                                    # (n_perms, *dims)
    A = np.abs(M)
    eps = tol * max(A.max(), np.finfo(float).tiny)                       # relative tolerance: sequenceness is << 1
    P = np.stack([1 + (A > A[i] + eps).sum(0) for i in range(n_perms)]) / n_perms
    P_max = None
    if cluster_threshold == 'perm':
        supra = P <= p_thresh
    elif cluster_threshold == 'maxlag':
        P_max = p_max_over_axis(A, lag_axis + 1 if lag_axis >= 0 else lag_axis, eps)
        supra = P_max <= p_thresh
    else:
        raise ValueError("cluster_threshold must be 'perm' or 'maxlag'")

    structure = ndimage.generate_binary_structure(M.ndim - 1, 1)
    null = np.array([max([abs(m) for _, m in clusters(M[i], supra[i], structure)], default=0.0)
                     for i in range(n_perms)])
    eps_mass = tol * max(null.max(), np.finfo(float).tiny)
    p_cluster = np.ones(M.shape[1:])
    found = []
    for mask, mass in clusters(M[0], supra[0], structure):
        p = np.mean(null >= abs(mass) - eps_mass)
        p_cluster[mask] = p
        found.append((mask, mass, p))
    return dict(mean=M[0], p_cell=P[0], p_maxlag=None if P_max is None else P_max[0], supra=supra[0],
                p_cluster=p_cluster, clusters=found, null=null, n_perms=n_perms, removed=removed)
