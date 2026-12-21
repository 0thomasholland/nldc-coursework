Exsisting work:
- Van Dinther et al. 2019 and Kowalczyk et al. 2023: apply EnKF to rate-and-state friction systems, but use perfect-model experiments and Gaussian posterior approximations
- Kaveh, Avouac & Stuart (2025): machine-learned reduced-order model with EnKF for chaotic earthquake sequences, again assuming Gaussian statistics
- The broader DA literature has identified non-Gaussian posteriors as a problem for EnKF in seismic cycle transitions, motivating mixture and particle-flow filters, but these are still ensemble-based approximations
- Grid-based exact Bayesian methods (e.g. GBEES) exist in the signal-processing literature but have not been applied to rate-and-state friction systems; in this project we therefore focused solely on the grid-based approach, leaving EnKF-style ensemble methods as future work


What i am doing differently:
- exact grid-based push-forward rather than an ensemble approximation, preserving the full non-Gaussian PDF structure — only tractable for this low-dimensional system, but gives a qualitatively cleaner picture of posterior evolution under chaos
- explicitly constructs a deterministic/stochastic model mismatch by assimilating against SDE truth with a deterministic forward model, making model error a direct object of study rather than absorbing it implicitly through ensemble inflation
- Addresses reanalysis (backward propagation of the posterior to recover the initial state), which is absent from the earthquake DA literature, connecting to Al-Attar’s framework and Gualandi et al. 2023’s characterisation of the system as a random attractor


# Work log

## 2026-12-21
- I went back over the submitted report after my lecturer's comment that the density propagation equations did not follow. The step through the delta function was wrong as written, although the code had the right formula. I rewrote the derivation.
- I kept the submitted version on the `submitted` branch, moved the IEnKF work into `ienkf/` and removed the old JAX and PNG branches.
- I fixed the code: each flow map is solved once, the probability lost off the grid is reported, SDE truths are seeded, and noise on x₂ and x₃ is independent. I added tests and a smoke mode. I have not re-run the full pipeline, so the saved results still come from the submitted code.
- I corrected the figures, which had been showing the true state as observations.
- I ran 120 replicated forecasts (`code/replicates.jl`). Noise weak enough to keep the truth on the grid is too weak to affect the forecast, so the experiment cannot compare noise types, and I withdrew the claim that slow-variable noise shortens forecasts more. Without the filter, noise on x₂ and x₃ does separate trajectories sooner.
- I recomputed the correlation dimension from longer runs (`code/dimension_long.jl`). It is 1.893 ± 0.009. My 1.507 came from fitting over scales where the slope is not level.
- I corrected the report and listed the changes in `report/ERRATA.md`.
- I deleted the old code and started a rebuild in which every result comes from many realisations. Radiation damping is now ν = 0.005, in Gualandi's range. κ′ = 0.795 is chaotic and 0.83 is periodic.
- I found that the submitted grid scheme loses the probability that goes through a slip event, because the density becomes thinner than a cell. The new one pushes probability forwards and conserves it. The old scheme still reproduces my submitted filter, in `code/checks/transport.jl`.
- I added a particle filter and rewrote the IEnKF from Sakov et al. (2017). On a linear problem one IEnKF cycle matches the Kalman filter to rounding error.
- My particle filter kept losing the truth until I started it from the model's own long-run states. An independent Gaussian start ignores that x₂ and x₃ have a correlation of 0.97.
- I ran short trials of three experiments (triggers, noise type, filters). I have not done the full runs. The four-variable model with pore pressure is future work, and so far the new code has no smoother.

## 2026-04-11
- Fixed and enhanced plotting for event forecasts and data assimilation (e.g., converted to z-score error metrics).
- Added progress bars to all compute stages for better tracking.
- Adjusted event prediction window parameters (reduced to 5 events for cleaner tracking).
- Major refactor: split massive plotting script into specialized modules (`plots_assimilation.jl`, `plots_deterministic.jl`, `plots_forecast.jl`, `plots_sde.jl`).
- Updated README.

## 2026-04-10
- Simplified the codebase significantly, organizing it into 7 distinct compute stages (`compute_1_deterministic.jl` through `compute_7_interval_sensitivity.jl`).
- Implemented and fixed the backward smoother for exact forward-backward (RTS) Bayesian reanalysis on the grid.
- Added comprehensive handling for assimilation against an SDE truth model.
- Removed legacy code, scripts, and old data files to streamline the repository.
- Updated README to reflect the specific project scope.

## 2026-04-09
- Refactored module imports for cleaner dependency management across the project.
- Updated plotting and refined the core event forecasting logic.

## 2026-04-02
- Refactored preliminary analysis scripts, including adding radiation damping (`ν_RAD = 0.001`) to the SDE truth model to match deterministic runs.
- Expanded the bifurcation parameter sweep resolution (`N_KAPPA = 1000`) and adjusted bounding parameters.
- Cleared out old cached `.jld2` data files and stale text logs to reset the environment.

## 2026-03-31
- Project repository cleanup (removing `.DS_Store` and configuring `.gitignore`).
- Ongoing core algorithm implementation and scaffolding.

## 2026-03-27
- Initial repository setup, migrating legacy code and structural foundations for the project.
- Shifted project significantly to Julia, designing a dual-attractor stochastic system with two stable limit cycles and noise-driven rare transitions (using `DifferentialEquations.jl` and `StochasticDiffEq.jl`) to learn how to use Julia (Spain field trip work - in comp sci fun repo)
- Set up a five-file structure and selected the Fokker-Planck push-forward for uncertainty propagation.
- Drafted the formal specification, establishing the four-section structure (deterministic ODE through SDE extension to grid-based Bayesian DA and model error experiment).
- Identified the backward posterior propagation (reanalysis) as a novel contribution absent from existing literature, and formalized literature comparisons and project keywords.

## 2026-03-16
- Prepared for a meeting with lecturer (Gualandi) having completed both practicals.
- Planned the presentation of the stochastic extension idea, establishing the distinction between SDE and SPDE approaches as an independent initiative.

## 2026-03-15
- Python project began: read practical PDFs and planned the initial class-based file structure (including `SpringSlider` and a stochastic subclass).
- Worked through the physics of the ODE equations and manually derived the Jacobian, leading to a conservation-like accounting insight.
- Fixed a subtle bug in the Jacobian implementation where `beta1` was used instead of `beta2` in the `x3` equation.
- Resolved trajectory divergence/overflow issues by fixing a right-hand side sign error, switching integration to DOP853 with tight tolerances, and correcting an off-by-one error in the Kaplan-Yorke formula.
- Achieved first confirmed working run with a Lyapunov spectrum of approximately `[0.008, -0.003, -0.087]`.

## 2026-04-12
- Removed the EnKF implementation and its usage from the codebase to align with the final project scope (grid-based Bayesian filter only).
- Simplified the observation-interval sensitivity experiment (`compute_7_interval_sensitivity.jl`) to report only grid-based metrics (RMSE, spread, z-score std, and skill) across Δt_obs / τ_L, and updated the summary output.
- Updated shared parameters to remove ensemble-specific settings and seeds, keeping only those needed for the deterministic/SDE grid-based experiments.
- Streamlined the interval-sensitivity plotting function to a grid-only figure, and updated the figure title and caption text to remove EnKF comparisons.
- Re-enabled the event forecast comparison figure in the main plotting script and regenerated the corresponding figure assets for the report.
- Revised discussion, methods, results, and conclusion sections in the manuscript to match the final scope (grid-based Bayes only, EnKF as future work) and refreshed associated figures to reflect the updated analysis.
- Investigated the Theiler window concept, marking the start of Practical 2 work.
