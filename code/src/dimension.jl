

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
    correlation_dimension(traj, ε_vals; theiler=0, n_pairs_max=5_000_000)
    -> (d₂, logC, logε, slope_region)

Estimate the correlation dimension using the Grassberger-Procaccia algorithm.

Arguments:
- `traj`: matrix (n_points × 3) of trajectory points (post-transient, subsampled)
- `ε_vals`: vector of radii at which to evaluate C(ε)
- `theiler`: Theiler window in samples (pairs with |i-j| < theiler are excluded)

Returns:
- `d₂`: estimated correlation dimension (slope in log-log scaling region)
- `logC`: log₁₀(C(ε))
- `logε`: log₁₀(ε)
- `slope_region`: indices of the identified scaling region
"""
function correlation_dimension(traj, ε_vals; theiler=0, n_subsample=5000)
    n = size(traj, 1)
    # Subsample if needed
    if n > n_subsample
        idx = round.(Int, LinRange(1, n, n_subsample))
        traj = traj[idx, :]
        n = n_subsample
    end

    n_ε = length(ε_vals)
    C = zeros(n_ε)
    n_pairs = 0

    prog_dim = Progress(n, 1, "  Correlation dim: ")
    # Count pairs within each radius (upper triangle only)
    @inbounds for i in 1:n
        for j in (i+1):n
            abs(i - j) < theiler && continue
            # Euclidean distance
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

    C ./= n_pairs   # normalise to [0,1]

    # Log-log
    mask = C .> 0
    logε = log10.(ε_vals[mask])
    logC = log10.(C[mask])

    # Identify scaling region: middle 50% of log-log range, trim flat ends
    n_good = length(logε)
    i1 = max(1, n_good ÷ 4)
    i2 = min(n_good, 3 * n_good ÷ 4)
    slope_region = i1:i2

    # Linear fit in scaling region
    d₂ = _linfit_slope(logε[slope_region], logC[slope_region])

    return d₂, logC, logε, slope_region
end

function _linfit_slope(x, y)
    n = length(x)
    n < 2 && return NaN
    x̄ = mean(x)
    ȳ = mean(y)
    slope = dot(x .- x̄, y .- ȳ) / dot(x .- x̄, x .- x̄)
    return slope
end
