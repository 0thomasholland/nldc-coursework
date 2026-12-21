# NLDC Coursework — Deterministic and Stochastic Chaos in a Rate-and-State Spring-Slider

This repository contains Julia code and a LaTeX report on deterministic and stochastic chaos in a low-dimensional rate-and-state spring-slider model. It covers grid-based Bayesian filtering, RTS smoothing and forecasting when the truth is stochastic and the forward model is not.

The report was submitted as coursework in April 2026. `main` holds a corrected version. The [`submitted`](https://github.com/0thomasholland/nldc-coursework/tree/submitted) branch holds the submitted report, and `report/ERRATA.md` lists the corrections.

- Report PDF: `report/report.pdf`
- Main Julia entry points: `code/compute.jl` (results), `code/plot.jl` (figures), `code/replicates.jl` (replicated experiments)
- Reusable Julia modules: `code/src/`
- Figures:
  - publication-ready PDFs: `report/figures/`
  - quick-look PNGs: `figures/`

---

## Project at a glance

### Scientific aim
This project studies a quasi-static, two-state-variable rate-and-state friction spring-slider system (three-dimensional state), which exhibits weak deterministic chaos. This project then assesses how stochastic forcing (SDE truth) impacts:

- attractor geometry and instability diagnostics,
- Bayesian state estimation (filter + RTS smoother),
- forecast skill and calibration.

### Methodological aim
The filter and Rauch–Tung–Striebel (RTS) smoother represent the posterior on a regular grid over the 3D state space. This avoids assuming a Gaussian posterior, but it adds interpolation error and scales poorly with dimension.

---

## Key findings (from the report)

- The undamped system is weakly chaotic: Lyapunov time 216 ± 10 model time units, Kaplan–Yorke dimension 2.057, correlation dimension 1.893 ± 0.009. With the radiation damping used in the SDE runs (ν = 1e-3) and no noise it is periodic.
- The filter recovers the two unobserved variables, and the smoother lowers their error by 31–72%.
- Forecasts stay within their stated uncertainty for 0.32–0.67 Lyapunov times. On the 50³ grid this is set mainly by interpolation error.
- The forecast experiment cannot show whether the type of noise matters: noise weak enough to keep the truth on the grid is too weak to affect the forecast. Without the filter, noise on shear stress and friction state separates trajectories sooner than equal relative noise on slip velocity.

For details, see `report/parts/{introduction,methods,results,discussion,conclusion}.tex` and the compiled `report/report.pdf`.

---

## Repository layout

### `code/`
Julia project environment and all computation.

- `code/Project.toml`, `code/Manifest.toml`  
  Pinned Julia environment.
- `code/compute.jl`  
  Runs the seven analysis stages and saves the results. It does not make figures.
- `code/params.jl`  
  Central parameters used across experiments.
- `code/plot.jl`  
  Makes the figures from the saved results.
- `code/replicates.jl`  
  Replicated forecast experiment and noise separation test.
- `code/dimension_long.jl`  
  Correlation dimension from long runs.
- `code/test/runtests.jl`  
  Tests.
- `code/checks/`  
  Scripts behind the sensitivity checks quoted in the corrected report. See its README.

#### `code/src/`
Reusable library code (model, diagnostics, assimilation, plotting utilities).

- `code/src/system.jl`  
  Model equations, Jacobian and integration.
- `code/src/SpringSlider.jl`  
  Module file: includes the other files and exports their functions.
- `code/src/lyapunov.jl`  
  Lyapunov exponent computation.
- `code/src/dimension.jl`  
  Attractor dimension estimation (e.g. correlation dimension).
- `code/src/bayesian.jl`  
  Grid-based Bayesian filtering + RTS smoothing + forecasting utilities.
- `code/src/plots*.jl`  
  Plotting helpers split by analysis type:
  - `plots_deterministic.jl`
  - `plots_sde.jl`
  - `plots_assimilation.jl`
  - `plots_forecast.jl`
  - `plots.jl` (shared)

#### `code/data/`
Saved results. Apart from `replicates_*` and `dimension_long*`, they come from the submitted code and have not been regenerated with the current code, which seeds the SDE truths and uses independent noise on x₂ and x₃.

#### `code/profiling/`
Profiling artifacts / scripts (performance investigation).

### `ienkf/`
Later work on an iterative ensemble Kalman filter. It is not part of the report.

---

## Running the code

### 1) Clone (Large File Support)
This repository uses Git LFS for large artifacts (e.g. figures and datasets). Make sure Git LFS is installed before cloning.

If you already cloned without LFS, run `git lfs pull` afterwards.

### 2) Instantiate the Julia environment
From `code/`:

```bash
julia --project=. -e "using Pkg; Pkg.instantiate()"
```

### 3) Check the installation
```bash
julia --project=. test/runtests.jl                      # about 30 s
SMOKE=1 julia --project=. --threads=auto compute.jl     # all stages, small sizes, about 2 min
```
The smoke run writes to `code/data/smoke/` and leaves the saved results alone.

### 4) Run
```bash
julia --project=. --threads=auto compute.jl             # full results
julia --project=. plot.jl                               # figures from the saved results
julia --project=. --threads=auto replicates.jl          # replicated experiments, several minutes
julia --project=. --threads=auto dimension_long.jl      # correlation dimension, about a minute
```
The submitted code took about 2 hours 20 minutes for the full pipeline on a 9950X with 128 GB of RAM. `compute.jl` moves the existing results to `code/data/old/<time>/` before it starts.

---

## Outputs

- `report/figures/*.pdf`  
  Figures used by the LaTeX report.
- `figures/*.png`  
  Quick-look versions of figures for easy browsing.

---

## Report

- Main TeX: `report/report.tex`
- Sections: `report/parts/*.tex`
- Bibliography: `report/references.bib`
- Compiled PDF: `report/report.pdf`
- Corrections to the submitted version: `report/ERRATA.md`

Build with pdfLaTeX (the class file does not work with XeLaTeX or LuaLaTeX), from `report/`: `latexmk -pdf report.tex`.

---

## Notes and limitations

- Grid-based Bayesian methods scale exponentially with state dimension; this approach is intentionally limited to low-dimensional systems.
- Forecast horizons and calibration can be sensitive to grid resolution, observation cadence, stochastic realisations, and initial conditions; see the report discussion for suggested robustness extensions.

---

## Disclosure and acknowledgements

I declare that the work is my own, except where acknowledgement is given. I used contextual autocomplete within Zed for programming assistance and Claude (Anthropic) for broad assistance with improving clarity and structure in writing and documenting my own code.

All substantive ideas, analyses, and conclusions are my own.
