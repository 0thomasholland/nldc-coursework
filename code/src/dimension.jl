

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
    C = zeros(n_ε)
    n_pairs = 0

    prog_dim = Progress(n, 1, "  Correlation dim: ")
    @inbounds for i in 1:n
        for j in (i+1):n
            abs(i - j) < theiler && continue
            d = 0.0
            for k in axes(traj, 2)
                d += (traj[i, k] - traj[j, k])^2
            end
            d = sqrt(d)
            n_pairs += 1
            for iε in 1:n_ε
                d < ε_vals[iε] && (C[iε] += 1.0)
            end
        end
        next!(prog_dim)
    end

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
