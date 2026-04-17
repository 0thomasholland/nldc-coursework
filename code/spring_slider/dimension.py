import numpy as np
from scipy.spatial import KDTree


def autocorr_zero(x, max_lag=500):
    n = len(x)
    max_lag = min(max_lag, n // 2)
    xc = x - np.mean(x)
    var_x = np.dot(xc, xc)
    if var_x == 0.0:
        return 1
    for lag in range(1, max_lag + 1):
        acf = np.dot(xc[: n - lag], xc[lag:]) / var_x
        if acf < 0.0:
            return lag
    return max_lag


def theiler_window(traj, dt=0.1):
    # use x1 component for autocorrelation
    x1 = traj[:, 0] if traj.ndim == 2 else traj
    return autocorr_zero(x1)


def correlation_dimension(traj, epsilon_vals=None, theiler=None, n_subsample=5000):
    n_total = traj.shape[0]

    # subsample if trajectory is large
    if n_total > n_subsample:
        idx = np.linspace(0, n_total - 1, n_subsample, dtype=int)
        pts = traj[idx]
    else:
        idx = np.arange(n_total)
        pts = traj

    n = len(pts)

    if theiler is None:
        theiler = theiler_window(pts)

    if epsilon_vals is None:
        # auto-select epsilon range from pairwise distances of a small sample
        sample_idx = np.linspace(0, n - 1, min(200, n), dtype=int)
        sample_pts = pts[sample_idx]
        dists_sample = []
        for i in range(len(sample_idx)):
            for j in range(i + 1, len(sample_idx)):
                dists_sample.append(np.linalg.norm(sample_pts[i] - sample_pts[j]))
        d_arr = np.array(dists_sample)
        d_max = np.max(d_arr)
        d_min_nonzero = np.min(d_arr[d_arr > 0])
        epsilon_vals = np.logspace(
            np.log10(max(d_min_nonzero, d_max * 0.001)),
            np.log10(d_max * 0.5),
            30,
        )

    n_eps = len(epsilon_vals)
    eps_max = float(np.max(epsilon_vals))

    tree = KDTree(pts)
    counts = np.zeros(n_eps, dtype=np.int64)

    for i in range(n):
        neighbors = tree.query_ball_point(pts[i], eps_max)
        for j in neighbors:
            # only count each pair once, apply Theiler window
            if j > i and abs(idx[i] - idx[j]) >= theiler:
                d = np.linalg.norm(pts[i] - pts[j])
                for ie in range(n_eps):
                    if d < epsilon_vals[ie]:
                        counts[ie] += 1

    # number of valid pairs
    theiler_adj = max(0, n - theiler)
    n_pairs = theiler_adj * (theiler_adj + 1) // 2
    if n_pairs == 0:
        n_pairs = 1

    C = counts.astype(float) / n_pairs

    # filter out near-zero counts
    mask = counts > 100
    if mask.sum() < 4:
        mask = counts > 0
    logeps = np.log10(epsilon_vals[mask])
    logC = np.log10(np.clip(C[mask], 1e-15, None))

    n_good = len(logeps)
    if n_good < 4:
        return {"d2": np.nan, "logC": logC, "logeps": logeps, "slope_region": slice(0, n_good)}

    window = max(4, n_good // 3)
    best_slope = -np.inf
    best_region = slice(0, min(window, n_good))
    i_start = max(0, n_good // 6)

    for i in range(i_start, n_good - window + 1):
        rng = slice(i, i + window)
        x_seg = logeps[rng]
        y_seg = logC[rng]
        slope = _linfit_slope(x_seg, y_seg)
        if slope > best_slope:
            best_slope = slope
            best_region = rng

    d2 = _linfit_slope(logeps[best_region], logC[best_region])

    return {"d2": float(d2), "logC": logC, "logeps": logeps, "slope_region": best_region}


def _linfit_slope(x, y):
    if len(x) < 2:
        return np.nan
    xm = x - np.mean(x)
    ym = y - np.mean(y)
    denom = np.dot(xm, xm)
    if denom == 0.0:
        return np.nan
    return float(np.dot(xm, ym) / denom)
