"""
Unified compute driver — runs all 7 stages in a single Julia process.

Eliminates repeated startup/compilation overhead from running each stage
as a separate `julia` invocation. Stages run sequentially since they share
global scope; the main win is paying package-loading cost once.

Usage:  julia --project --threads=auto compute_all.jl
"""

include("compute_preamble.jl")

# Override tlog to log to both terminal and file for the unified run
const _log_io = open(joinpath(DATA_DIR, "compute_log.txt"), "w")
tlog(args...) = (println(args...); println(_log_io, args...); flush(_log_io))

tlog("=== Unified Compute Pipeline ===\n")
tlog("Started: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")
tlog("Threads: $(Threads.nthreads())\n")

try
    tlog("[1/7] Deterministic analysis")
    include("compute_1_deterministic.jl")

    tlog("\n[2/7] SDE ensemble")
    include("compute_2_sde.jl")

    tlog("\n[3/7] IEnKF DA")
    include("compute_3_enkf.jl")

    tlog("\n[4/7] IEnKF event forecasting")
    include("compute_4_enkf_forecast.jl")

    tlog("\n[5/7] Bifurcation diagram")
    include("compute_5_bifurcation.jl")

    tlog("\n[6/7] Predictability horizon")
    include("compute_6_predictability.jl")

    tlog("\n[7/7] IEnKF interval sensitivity")
    include("compute_7_enkf_sensitivity.jl")

    tlog("\n=== All compute stages complete ===")
    tlog("Finished: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")

catch e
    tlog("\n=== Compute failed ===")
    tlog("Error: $e")
    rethrow(e)
finally
    close(_log_io)
end
