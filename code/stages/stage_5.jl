# Stage 5: Bifurcation diagram — κ′ sweep with local maxima detection.
# Extracted from compute_5_bifurcation.jl (body only — preamble in compute_all.jl)

tlog("── Section 6: Bifurcation Diagram ──")

kappa_prime_vals = LinRange(KAPPA_LO, KAPPA_HI, N_KAPPA)
tlog("  κ′ sweep: $KAPPA_LO → $KAPPA_HI, N = $N_KAPPA")

maxima_by_kappa = Vector{Vector{Float64}}(undef, N_KAPPA)

tlog("  Running sweep (threaded)...")
prog_bif = Progress(N_KAPPA, 1, "  Bifurcation: ")
Threads.@threads for idx in 1:N_KAPPA
    κp = kappa_prime_vals[idx]
    p_bif = make_params(; κ_prime=κp)
    prob = ODEProblem(ode!, float.(u0), (0.0, T_BIF_END), p_bif)
    sol_bif = solve(prob, Vern9(); abstol=ABSTOL_DA, reltol=RELTOL_DA, saveat=DT_BIF_SAVE, verbose=false)
    post_idx = findfirst(sol_bif.t .>= T_BIF_TRANSIENT)
    if isnothing(post_idx)
        maxima_by_kappa[idx] = Float64[]
    else
        x1_post = [u_bif[1] for u_bif in sol_bif.u[post_idx:end]]
        maxima_by_kappa[idx] = find_local_maxima(x1_post)
    end
    next!(prog_bif)
end
tlog("  Sweep complete. κ′ values with ≥1 maximum: $(count(m -> !isempty(m), maxima_by_kappa))")

jldsave(joinpath(DATA_DIR, "bifurcation.jld2");
    kappa_prime_vals=collect(kappa_prime_vals), maxima_by_kappa)
tlog("  Saved bifurcation.jld2")
