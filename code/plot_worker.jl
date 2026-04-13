"""
Plot worker — polls for .jld2 data files and generates figures as they appear.

Run as a background process alongside compute_all.jl. Loads CairoMakie once,
then dispatches plot sections as soon as their data files exist.

Usage:  julia --project --threads=auto plot_worker.jl &
"""

using JLD2, Statistics, LinearAlgebra
using CairoMakie

include("src/SpringSlider.jl");
using .SpringSlider;

const DATA_DIR = joinpath(@__DIR__, "data")
const FIGURES_DIR = joinpath(@__DIR__, "..", "figures")
const PDF_DIR = joinpath(@__DIR__, "..", "report", "figures")

mkpath(FIGURES_DIR)
mkpath(PDF_DIR)
set_pdf_dir(PDF_DIR)

include("plot_sections.jl")

const POLL_INTERVAL = 2.0   # seconds between file-existence checks
const TIMEOUT_S = 3600.0    # hard timeout (1 hour)

"""
    wait_for_file(path; timeout) -> Bool

Block until `path` exists or timeout/failure. Returns true if file found.
"""
function wait_for_file(path::String; timeout=TIMEOUT_S)
    deadline = time() + timeout
    while !isfile(path)
        remaining = deadline - time()
        remaining <= 0 && return false
        isfile(joinpath(DATA_DIR, ".failed")) && return false
        sleep(min(POLL_INTERVAL, remaining))
    end
    # Brief pause for write completion
    sleep(0.5)
    return true
end

function run_plot_worker()
    t_start = time()

    println("=== Plot worker started (polling every $(POLL_INTERVAL)s) ===")

    # Channel for cross-section dependency: Section 4 needs bayes_det.jld2 too
    bayes_det_ready = Channel{Bool}(1)

    tasks = Dict{Symbol, Task}()

    # Section 1: deterministic.jld2
    tasks[:s1] = @async begin
        if wait_for_file(joinpath(DATA_DIR, "deterministic.jld2"))
            plot_section_1_deterministic()
        end
    end

    # Section 2: sde_ensembles.jld2 + deterministic.jld2
    tasks[:s2] = @async begin
        if wait_for_file(joinpath(DATA_DIR, "sde_ensembles.jld2"))
            plot_section_2_sde()
        end
    end

    # Section 3: bayes_det.jld2 — also signals readiness for Section 4
    tasks[:s3] = @async begin
        if wait_for_file(joinpath(DATA_DIR, "bayes_det.jld2"))
            plot_section_3_bayes_det()
            put!(bayes_det_ready, true)
        else
            put!(bayes_det_ready, false)
        end
    end

    # Section 4: bayes_sde.jld2 + bayes_det.jld2 (cross-section comparison)
    tasks[:s4] = @async begin
        sde_ok = wait_for_file(joinpath(DATA_DIR, "bayes_sde.jld2"))
        det_ok = take!(bayes_det_ready)  # wait for Section 3's file too
        if sde_ok && det_ok
            # Also wait briefly for optional bayes_sde_x23.jld2
            sleep(2.0)
            plot_section_4_bayes_sde()
        end
    end

    # Section 5: event_forecast.jld2
    tasks[:s5] = @async begin
        if wait_for_file(joinpath(DATA_DIR, "event_forecast.jld2"))
            plot_section_5_event_forecast()
        end
    end

    # Section 6: bifurcation.jld2
    tasks[:s6] = @async begin
        if wait_for_file(joinpath(DATA_DIR, "bifurcation.jld2"))
            plot_section_6_bifurcation()
        end
    end

    # Section 7: interval_sensitivity.jld2
    tasks[:s7] = @async begin
        if wait_for_file(joinpath(DATA_DIR, "interval_sensitivity.jld2"))
            plot_section_7_interval_sensitivity()
        end
    end

    # Wait for all tasks, catching errors per-task
    for (name, task) in tasks
        try
            wait(task)
        catch e
            @warn "Plot task $name failed" exception=(e, catch_backtrace())
        end
    end

    elapsed = time() - t_start
    println("\n=== Plot worker finished in $(round(elapsed, digits=1))s ===")
end

run_plot_worker()
