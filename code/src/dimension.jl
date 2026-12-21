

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
    autocorr_efold(x; max_lag=nothing) -> Int

Return the lag (in samples) at which the normalised autocorrelation of `x`
first drops below 1/e.  Here it comes before the zero crossing, so as a
Theiler window it excludes fewer pairs and is the less conservative choice.
"""
function autocorr_efold(x; max_lag=nothing)
    n = length(x)
    max_lag = isnothing(max_lag) ? n ÷ 2 : max_lag
    x̄ = mean(x)
    xc = x .- x̄
    var_x = dot(xc, xc)
    threshold = 1 / exp(1)
    for lag in 1:max_lag
        acf = dot(@view(xc[1:n-lag]), @view(xc[lag+1:n])) / var_x
        acf < threshold && return lag
    end
    return max_lag
end

"""
    theiler_window_efold(x, dt=0.1) -> Int

Return the Theiler window in samples from the first 1/e crossing of the
autocorrelation of `x`.
"""
theiler_window_efold(x, dt=0.1) = autocorr_efold(x)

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

    # Cache-friendly: SVector{3} for each point (contiguous, SIMD-friendly)
    pts = [SVector(traj[i, 1], traj[i, 2], traj[i, 3]) for i in 1:n]

    # Per-thread histogram: bin k holds pairs with ε[k-1] ≤ d < ε[k]
    # Extra overflow bin (index n_ε+1) absorbs pairs with d ≥ ε[n_ε]
    # threadid() can reach nthreads(:default) + nthreads(:interactive), so size accordingly
    n_th = Threads.nthreads(:default) + Threads.nthreads(:interactive)
    C_hist = [zeros(n_ε + 1) for _ in 1:n_th]
    n_pairs_local = zeros(Int, n_th)

    # Precompute log-spacing constants for O(1) bin index (ε_vals is log-uniform)
    ε_log_min  = log10(ε_vals[1])
    ε_log_step = log10(ε_vals[2] / ε_vals[1])

    prog_dim = Progress(n, 1, "  Correlation dim: ")
    Threads.@threads for i in 1:n
        tid = Threads.threadid()
        h = C_hist[tid]
        @inbounds for j in (i + max(1, theiler)):n
            dp = pts[i] - pts[j]
            d² = dp[1]^2 + dp[2]^2 + dp[3]^2
            n_pairs_local[tid] += 1
            cutoff = d² > 0 ? clamp(floor(Int, (log10(d²) * 0.5 - ε_log_min) / ε_log_step) + 2, 1, n_ε + 1) : 1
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
    correlation_counts(segments, ε_vals; theiler, n_ref=2000) -> (counts, pairs)

Count pairs closer than each ε between `n_ref` reference points and every point of
several independent trajectories, which costs O(n_ref × n) and so allows long runs.
`counts[k, a, b]` holds pairs within `ε_vals[k]` with the reference in segment `a` and
the other point in `b`; `pairs[a, b]` is the number compared. Pairs in the same segment
closer than `theiler` samples are skipped. `ε_vals` must be sorted.
"""
function correlation_counts(segments, ε_vals; theiler, n_ref=2000)
    n_seg, n_ε = length(segments), length(ε_vals)
    ε²_max = ε_vals[end]^2
    refs = [(a, i) for a in 1:n_seg for i in round.(Int, LinRange(1, length(segments[a]), n_ref ÷ n_seg))]
    found = zeros(Int, n_ε, n_seg, length(refs))
    compared = zeros(Int, n_seg, length(refs))
    Threads.@threads for r in eachindex(refs)
        a, i = refs[r]
        x = segments[a][i]
        for b in 1:n_seg
            @inbounds for j in eachindex(segments[b])
                a == b && abs(i - j) < theiler && continue
                compared[b, r] += 1
                d² = sum(abs2, segments[b][j] - x)
                d² < ε²_max && (found[searchsortedlast(ε_vals, sqrt(d²))+1, b, r] += 1)
            end
        end
    end
    counts, pairs = zeros(Int, n_ε, n_seg, n_seg), zeros(Int, n_seg, n_seg)
    for (r, (a, _)) in enumerate(refs)
        counts[:, a, :] .+= @view found[:, :, r]
        pairs[a, :] .+= @view compared[:, r]
    end
    return cumsum(counts; dims=1), pairs
end

"""
    dimension_fit(ε_vals, counts, pairs, range; keep) -> Float64

Correlation dimension from a straight-line fit over the ε indices in `range`, using the
segments in `keep`.
"""
function dimension_fit(ε_vals, counts, pairs, range; keep=axes(pairs, 1))
    C = [sum(@view counts[k, keep, keep]) for k in range] ./ sum(@view pairs[keep, keep])
    return _linfit_slope(log10.(ε_vals[range]), log10.(C))
end

"""
    dimension_jackknife(ε_vals, counts, pairs, range) -> (d₂, standard error)

As `dimension_fit`, with a standard error from leaving out one segment at a time.
"""
function dimension_jackknife(ε_vals, counts, pairs, range)
    n = size(pairs, 1)
    d = [dimension_fit(ε_vals, counts, pairs, range; keep=setdiff(1:n, a)) for a in 1:n]
    return dimension_fit(ε_vals, counts, pairs, range), sqrt((n - 1) / n * sum(abs2, d .- mean(d)))
end

"""
    _find_scaling_region(logε, logC; min_C, max_C, min_points, r2_threshold, min_slope, k_frac,
                         flatness_threshold, α)
    -> (slope_region::UnitRange, local_slope::Vector)

Detect the power-law scaling region via a Growth & Validation cycle:

  Phase A – sweep all windows of initial size k (≈ k_frac × valid range),
            computing R², slope, and slope_std for each.
  Phase B – discard windows where R² < r2_threshold, slope < min_slope,
            or std(local_slope) ≥ flatness_threshold.  The flatness filter
            directly rejects curved transition regions (scaling → saturation)
            that high R² alone cannot distinguish from a true plateau.
  Phase C – greedily grow each surviving window rightward while all three
            constraints continue to hold.

Winner is chosen by quality score  Q = length / (1 + α × slope_std),
which rewards long, flat plateaux rather than long, well-fitted-by-a-line
regions (the old R²-based score admitted slowly curving transitions).
R² ≥ r2_threshold and slope ≥ min_slope act as hard gates, not objectives.

Excludes:
- Small ε: C < min_C  (noise floor)
           This also drops small scales that are well sampled. For this attractor
           they are where the slope levels off, so the region found here gives
           d₂ ≈ 1.5 instead of 1.9. Use `correlation_counts` for the estimate.
- Large ε: C > max_C  (saturation + transition; keep this ≤ 0.20 to stay
           inside the genuine scaling regime)
"""
function _find_scaling_region(logε, logC;
                               min_C=0.005, max_C=0.20, min_points=5,
                               r2_threshold=0.99, min_slope=0.5, k_frac=0.25,
                               flatness_threshold=0.10, α=10.0)
    n = length(logε)
    n < 4 && return 1:n, fill(NaN, n)

    C_vals = 10 .^ logC
    valid_mask = (C_vals .> min_C) .& (C_vals .< max_C)
    valid_idx  = findall(valid_mask)

    # Local slopes via central differences (returned for diagnostic plotting)
    local_slope = fill(NaN, n)
    for i in 2:n-1
        local_slope[i] = (logC[i+1] - logC[i-1]) / (logε[i+1] - logε[i-1])
    end
    n > 1 && (local_slope[1] = (logC[2] - logC[1]) / (logε[2] - logε[1]))
    n > 1 && (local_slope[n] = (logC[n] - logC[n-1]) / (logε[n] - logε[n-1]))
    for i in 1:n
        valid_mask[i] || (local_slope[i] = NaN)
    end

    length(valid_idx) < min_points && return (1:n), local_slope

    i_lo, i_hi = valid_idx[1], valid_idx[end]
    n_v = i_hi - i_lo + 1

    k = clamp(round(Int, n_v * k_frac), min_points, n_v)

    # Phase A + B: slide window of size k, keep candidates passing all filters
    candidates = UnitRange{Int}[]
    for start in i_lo:(i_hi - k + 1)
        stop = start + k - 1
        slope, r2, _ = _linfit_stats(logε[start:stop], logC[start:stop])
        slope_std = std(filter(!isnan, local_slope[start:stop]))
        r2 >= r2_threshold && slope >= min_slope && slope_std < flatness_threshold &&
            push!(candidates, start:stop)
    end

    # Fallback: if no candidate passes, return middle of valid range
    if isempty(candidates)
        mid = i_lo + (n_v - k) ÷ 2
        return mid:(mid + k - 1), local_slope
    end

    # Phase C + scoring: greedily grow each candidate, track best Q
    best_range = candidates[1]
    best_Q     = -Inf

    for seed in candidates
        start = first(seed)
        stop  = last(seed)

        # Grow rightward while all constraints hold
        while stop + 1 <= i_hi
            slope, r2, _ = _linfit_stats(logε[start:stop+1], logC[start:stop+1])
            slope_std = std(filter(!isnan, local_slope[start:stop+1]))
            r2 >= r2_threshold && slope >= min_slope && slope_std < flatness_threshold ?
                (stop += 1) : break
        end

        slope_std = std(filter(!isnan, local_slope[start:stop]))
        Q = (stop - start + 1) / (1 + α * slope_std)
        if Q > best_Q
            best_Q     = Q
            best_range = start:stop
        end
    end

    return best_range, local_slope
end

"""
    _linfit_stats(x, y) -> (slope, R², RMSE)

OLS slope, coefficient of determination, and root-mean-square residual.
"""
function _linfit_stats(x, y)
    n = length(x)
    n < 2 && return NaN, 0.0, Inf
    x̄ = mean(x);  ȳ = mean(y)
    dx = x .- x̄;  dy = y .- ȳ
    Sxx = dot(dx, dx);  Sxy = dot(dx, dy);  Syy = dot(dy, dy)
    slope = Sxy / Sxx
    ŷ     = slope .* (x .- x̄) .+ ȳ
    ss_res = sum(abs2, y .- ŷ)
    r2   = 1 - ss_res / max(Syy, eps())
    rmse = sqrt(ss_res / n)
    return slope, r2, rmse
end

function _linfit_slope(x, y)
    n = length(x)
    n < 2 && return NaN
    x̄ = mean(x)
    ȳ = mean(y)
    slope = dot(x .- x̄, y .- ȳ) / dot(x .- x̄, x .- x̄)
    return slope
end

"""
    _linfit_slope_se(x, y) -> (slope, slope_se)

OLS slope and its standard error: SE = sqrt(MSE / Sxx).
"""
function _linfit_slope_se(x, y)
    n = length(x)
    n < 3 && return NaN, NaN
    x̄ = mean(x); ȳ = mean(y)
    dx = x .- x̄; dy = y .- ȳ
    Sxx   = dot(dx, dx)
    slope = dot(dx, dy) / Sxx
    ss_res = sum(abs2, y .- (slope .* (x .- x̄) .+ ȳ))
    mse   = ss_res / (n - 2)
    return slope, sqrt(mse / Sxx)
end

"""
    theiler_sweep(traj, ε_vals, theiler_vals; n_subsample=5000)
    -> (d2_vals, d2_se_vals, logε_by_T, logC_by_T)

Compute the correlation dimension for a range of Theiler window values in a
single O(n²) pair-distance pass.  Pairs are binned simultaneously by (ε, Δt),
so different temporal-exclusion thresholds are applied by cumulative-summing
the per-interval histograms — avoiding redundant recomputation.

`theiler_vals`: integer sample counts, need not be sorted. They count samples of the
trajectory after subsampling, so with n > n_subsample each spans more time.
Returns the OLS slope and its standard error for each Theiler value.
`logε_by_T` and `logC_by_T` are matched per-theiler axes (each may have different
length due to different C > 0 masks).
"""
function theiler_sweep(traj, ε_vals, theiler_vals; n_subsample=5000)
    n = size(traj, 1)
    if n > n_subsample
        idx = round.(Int, LinRange(1, n, n_subsample))
        traj = traj[idx, :]
        n = n_subsample
    end

    n_ε  = length(ε_vals)
    n_T  = length(theiler_vals)
    T_sorted = sort(theiler_vals)

    # Precompute log-spacing constants for O(1) bin index (ε_vals is log-uniform)
    ε_log_min  = log10(ε_vals[1])
    ε_log_step = log10(ε_vals[2] / ε_vals[1])

    pts = [SVector(traj[i, 1], traj[i, 2], traj[i, 3]) for i in 1:n]

    # Bin pairs into (n_T + 1) temporal intervals (0-indexed, stored 1-based):
    #   interval 0      → Δt < T[1]           excluded for all Theiler windows
    #   interval k      → T[k] ≤ Δt < T[k+1]  included for Theiler ≤ T[k]
    #   interval n_T    → Δt ≥ T[n_T]          included for all windows
    # For Theiler T[k_T]: include intervals k_T..n_T  (pairs with Δt ≥ T[k_T]).
    n_intervals = n_T + 1
    n_th = Threads.nthreads(:default) + Threads.nthreads(:interactive)
    C_hists   = [[zeros(n_ε + 1) for _ in 1:n_intervals] for _ in 1:n_th]
    n_pairs_iv = [zeros(Int, n_intervals) for _ in 1:n_th]

    prog_sw = Progress(n, 1, "  Theiler sweep: ")
    Threads.@threads for i in 1:n
        tid = Threads.threadid()
        hs  = C_hists[tid]
        nps = n_pairs_iv[tid]
        @inbounds for j in (i + 1):n
            Δt = j - i
            # interval_idx = number of T_sorted values ≤ Δt  (0..n_T)
            interval_idx = searchsortedfirst(T_sorted, Δt, lt=(<=)) - 1
            dp = pts[i] - pts[j]
            d² = dp[1]^2 + dp[2]^2 + dp[3]^2
            cutoff = d² > 0 ? clamp(floor(Int, (log10(d²) * 0.5 - ε_log_min) / ε_log_step) + 2, 1, n_ε + 1) : 1
            hs[interval_idx + 1][cutoff] += 1.0
            nps[interval_idx + 1] += 1
        end
        next!(prog_sw)
    end

    # Reduce across threads
    C_hist_all  = [sum(C_hists[t][k]  for t in 1:n_th) for k in 1:n_intervals]
    n_pairs_all = [sum(n_pairs_iv[t][k] for t in 1:n_th) for k in 1:n_intervals]

    d2_vals    = Float64[]
    d2_se_vals = Float64[]
    logC_by_T  = Vector{Vector{Float64}}()
    logε_by_T  = Vector{Vector{Float64}}()

    for k_T in 1:n_T
        # Sum intervals k_T..n_T (1-based: k_T+1..n_intervals) → pairs with Δt ≥ T[k_T]
        C_hist_k  = sum(C_hist_all[k_T + 1 : n_intervals])
        n_pairs_k = sum(n_pairs_all[k_T + 1 : n_intervals])

        if n_pairs_k == 0
            push!(d2_vals, NaN); push!(d2_se_vals, NaN)
            push!(logC_by_T, Float64[]); push!(logε_by_T, Float64[])
            continue
        end

        C = cumsum(C_hist_k[1:n_ε])
        C ./= n_pairs_k

        mask   = C .> 0
        logε_k = log10.(ε_vals[mask])
        logC_k = log10.(C[mask])
        push!(logC_by_T, logC_k)
        push!(logε_by_T, logε_k)

        slope_region, _ = _find_scaling_region(logε_k, logC_k)
        slope, slope_se = _linfit_slope_se(logε_k[slope_region], logC_k[slope_region])
        push!(d2_vals, slope)
        push!(d2_se_vals, slope_se)
    end

    return d2_vals, d2_se_vals, logε_by_T, logC_by_T
end

"""
    correlation_dimension_multi(traj, ε_vals, theiler_vals; n_subsample=5000)
    -> (d2_vals, logC_by_T, logε_by_T, slope_regions, local_slopes)

Single O(n²) pass for multiple Theiler windows, returning full plotting outputs.
Wraps `theiler_sweep` and post-processes each logC curve with `_find_scaling_region`.

Returns:
- `d2_vals`:      correlation dimension estimate for each theiler value
- `logC_by_T`:    logC curves, one per theiler value
- `logε_by_T`:    matched log₁₀(ε) axes, one per theiler value
- `slope_regions`: scaling-region UnitRanges, one per theiler value
- `local_slopes`:  local slope vectors (for diagnostic plots), one per theiler value
"""
function correlation_dimension_multi(traj, ε_vals, theiler_vals; n_subsample=5000)
    d2_vals, _, logε_by_T, logC_by_T = theiler_sweep(traj, ε_vals, theiler_vals; n_subsample)
    slope_regions = Vector{UnitRange{Int}}(undef, length(theiler_vals))
    local_slopes  = Vector{Vector{Float64}}(undef, length(theiler_vals))
    for (k, (logε, logC)) in enumerate(zip(logε_by_T, logC_by_T))
        sr, ls = _find_scaling_region(logε, logC)
        slope_regions[k] = sr
        local_slopes[k]  = ls
    end
    return d2_vals, logC_by_T, logε_by_T, slope_regions, local_slopes
end
