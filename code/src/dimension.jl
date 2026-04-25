

# ---------------------------------------------------------------------------
# Correlation dimension (Grassberger-Procaccia 1983)
# ---------------------------------------------------------------------------

"""
    autocorr_zero(x; max_lag=nothing) -> Int

Return the lag (in samples) at which the normalised autocorrelation of `x`
first crosses zero.  Used to set the Theiler window.
"""
function autocorr_zero(x; max_lag=nothing)
    n = length(x)
    max_lag = isnothing(max_lag) ? n ÷ 2 : max_lag
    x̄ = mean(x)
    xc = x .- x̄
    var_x = dot(xc, xc)
    for lag in 1:max_lag
        acf = dot(@view(xc[1:n-lag]), @view(xc[lag+1:n])) / var_x
        acf < 0 && return lag
    end
    return max_lag
end

"""
    theiler_window(x, dt=0.1) -> Int

Return the Theiler window in samples from the first zero of the
autocorrelation of `x`.
"""
theiler_window(x, dt=0.1) = autocorr_zero(x)

"""
    correlation_dimension(traj, ε_vals; theiler=0, n_subsample=5000)
    -> (d₂, logC, logε, slope_region, local_slope)

Estimate the correlation dimension using the Grassberger-Procaccia algorithm
with automatic scaling-region detection via local slope plateau finding.

Arguments:
- `traj`: matrix (n_points × 3) of trajectory points (post-transient, subsampled)
- `ε_vals`: vector of radii at which to evaluate C(ε)
- `theiler`: Theiler window in samples (pairs with |i-j| < theiler are excluded)
- `n_subsample`: maximum number of trajectory points to use

Returns:
- `d₂`: estimated correlation dimension (slope over the detected scaling region)
- `logC`: log₁₀(C(ε)) at all ε
- `logε`: log₁₀(ε) at all ε
- `slope_region`: indices into logε/logC of the detected scaling region
- `local_slope`: central-difference local slope d(logC)/d(logε) at every point
                 (NaN outside valid C range; useful for plotting the plateau)
"""
function correlation_dimension(traj, ε_vals; theiler=0, n_subsample=5000)
    n = size(traj, 1)
    if n > n_subsample
        idx = round.(Int, LinRange(1, n, n_subsample))
        traj = traj[idx, :]
        n = n_subsample
    end

    n_ε = length(ε_vals)

    # Work in squared-distance space — eliminates sqrt per pair
    # ε_vals assumed sorted ascending (true for all callers using exp10.(range(...)))
    ε²_vals = ε_vals .^ 2

    # Cache-friendly: SVector{3} for each point (contiguous, SIMD-friendly)
    pts = [SVector(traj[i, 1], traj[i, 2], traj[i, 3]) for i in 1:n]

    # Per-thread histogram: bin k holds pairs with ε[k-1] ≤ d < ε[k]
    # Extra overflow bin (index n_ε+1) absorbs pairs with d ≥ ε[n_ε]
    # threadid() can reach nthreads(:default) + nthreads(:interactive), so size accordingly
    n_th = Threads.nthreads(:default) + Threads.nthreads(:interactive)
    C_hist = [zeros(n_ε + 1) for _ in 1:n_th]
    n_pairs_local = zeros(Int, n_th)

    prog_dim = Progress(n, 1, "  Correlation dim: ")
    Threads.@threads for i in 1:n
        tid = Threads.threadid()
        h = C_hist[tid]
        @inbounds for j in (i + 1):n
            j - i < theiler && continue
            dp = pts[i] - pts[j]
            d² = dp[1]^2 + dp[2]^2 + dp[3]^2
            n_pairs_local[tid] += 1
            # O(log n_ε) binary search: first k where ε²[k] > d² (i.e. d < ε[k])
            cutoff = searchsortedfirst(ε²_vals, d², lt = (<=))
            h[cutoff] += 1.0
        end
        next!(prog_dim)
    end

    # Reduce thread histograms → CDF, normalise
    C_hist_total = sum(C_hist)
    C = cumsum(C_hist_total[1:n_ε])   # drop overflow bin after cumsum
    n_pairs = sum(n_pairs_local)
    C ./= n_pairs

    mask = C .> 0
    logε = log10.(ε_vals[mask])
    logC = log10.(C[mask])

    slope_region, local_slope = _find_scaling_region(logε, logC)
    d₂ = _linfit_slope(logε[slope_region], logC[slope_region])

    return d₂, logC, logε, slope_region, local_slope
end

"""
    _find_scaling_region(logε, logC; min_C=0.005, max_C=0.90, min_points=5)
    -> (slope_region::UnitRange, local_slope::Vector)

Detect the power-law scaling region of the correlation integral by finding the
contiguous window (of width ≈ one-third of the valid ε range) where the local
slope d(logC)/d(logε) is most stable (minimum standard deviation).

Excludes:
- Small ε: C < min_C  (noise floor — fewer than 0.5% of pairs within ε)
- Large ε: C > max_C  (saturation — slope is collapsing toward zero as C→1)

Returns the range indices into logε/logC and the full local-slope vector
(NaN at excluded points, for diagnostic plotting).
"""
function _find_scaling_region(logε, logC; min_C=0.005, max_C=0.90, min_points=5)
    n = length(logε)
    n < 4 && return 1:n, fill(NaN, n)

    C_vals = 10 .^ logC
    valid_mask = (C_vals .> min_C) .& (C_vals .< max_C)
    valid_idx  = findall(valid_mask)

    # Local slopes via central differences at every point
    local_slope = fill(NaN, n)
    for i in 2:n-1
        local_slope[i] = (logC[i+1] - logC[i-1]) / (logε[i+1] - logε[i-1])
    end
    # One-sided at endpoints
    n > 1 && (local_slope[1] = (logC[2] - logC[1]) / (logε[2] - logε[1]))
    n > 1 && (local_slope[n] = (logC[n] - logC[n-1]) / (logε[n] - logε[n-1]))
    # Zero out outside valid range so NaN doesn't propagate into window search
    for i in 1:n
        valid_mask[i] || (local_slope[i] = NaN)
    end

    length(valid_idx) < min_points && return (1:n), local_slope

    i_lo, i_hi = valid_idx[1], valid_idx[end]
    n_v = i_hi - i_lo + 1

    # Sliding window of width ≈ n_v/3 (at least min_points wide)
    win = max(min_points, n_v ÷ 3)
    win = min(win, n_v)   # can't exceed valid range

    best_std = Inf
    best_start = i_lo
    for k in i_lo:(i_hi - win + 1)
        window_slopes = local_slope[k:k+win-1]
        any(isnan, window_slopes) && continue
        s = std(window_slopes)
        if s < best_std
            best_std = s
            best_start = k
        end
    end

    return best_start:(best_start + win - 1), local_slope
end

function _linfit_slope(x, y)
    n = length(x)
    n < 2 && return NaN
    x̄ = mean(x)
    ȳ = mean(y)
    slope = dot(x .- x̄, y .- ȳ) / dot(x .- x̄, x .- x̄)
    return slope
end
