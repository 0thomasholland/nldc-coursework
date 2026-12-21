# Checks quoted in the corrected report

These scripts were written to check the submitted report. They run against the submitted code and its saved data, not the current code, and are kept as they were run apart from the paths.

```bash
git worktree add ../nldc-submitted submitted      # from the repository root
export SUBMITTED_CODE=$PWD/../nldc-submitted/code
export CHECKS_OUT=$(mktemp -d)                    # intermediate files
julia --project=$SUBMITTED_CODE --threads=auto code/checks/filter/nd.jl
```

| Result in the report | Script |
| --- | --- |
| RMSE, mass scores, horizons and calibration crossings | `saved/nums.jl`, `saved/spot.jl` |
| Correlation dimension against fitting range | `saved/d2.jl` |
| Comparison with the climatological forecast | `filter/a2.jl` |
| Variance added by interpolation | `filter/nd.jl`, `filter/nd2.jl` |
| Particle forecasts without interpolation | `filter/v1.jl`, then `filter/nd3.jl` |
| Truth off the grid, collapsed posteriors | `filter/v1.jl`, then `filter/ep.jl` |
| Other grid sizes | `filter/v1.jl`, then `filter/gc.jl 50,52,140 3` |
| 80 random seeds | `filter/s3m.jl` |
| Uncertainty of the Lyapunov exponents | `chaos/c_lam.jl`, `sde/s4b_lambda.jl` |
| Chaotic band in κ′ | `chaos/c_sweep.jl`, `chaos/d_fine.jl`, `chaos/g_fine.jl` |
| Motion with radiation damping | `chaos/e_nu.jl`, `sde/s4b_lambda.jl`, `sde/s8_misc.jl` |
| Ensemble spread by forced variable | `sde/s7_spread.jl a`, then `b` and `c` |
