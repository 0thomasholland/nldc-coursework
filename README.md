# NLDC Coursework — Deterministic and Stochastic Chaos in a Rate-and-State Spring-Slider

This repository contains Julia code and a LaTeX report on deterministic and stochastic chaos in a low-dimensional rate-and-state spring-slider model. It covers grid-based Bayesian filtering, RTS smoothing and forecasting when the truth is stochastic and the forward model is not.

The report was submitted as coursework in April 2026. `main` holds a corrected version. The [`submitted`](https://github.com/0thomasholland/nldc-coursework/tree/submitted) branch holds the submitted report, and `report/ERRATA.md` lists the corrections.

- Report PDF: `report/report.pdf`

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

The code in `code/` is being rebuilt so that every result comes from many realisations. **The report has not caught up with it.** The report's results come from the previous code, at the [`corrected-report`](https://github.com/0thomasholland/nldc-coursework/tree/corrected-report/code) tag.

### `code/`

- `src/`: the `SpringSlider` package.
  - `model.jl`: equations, Jacobian, parameters. Radiation damping is on by default (ν = 0.005, in the range used by Gualandi et al. 2023).
  - `simulate.jl`: paths with and without noise, slip events, waiting times.
  - `chaos.jl`: Lyapunov exponents, Kaplan–Yorke and correlation dimension.
  - `particles.jl`, `ienkf.jl`, `grid.jl`: three filters with the same inputs and outputs: a particle filter (main method), an iterative ensemble Kalman filter, and a grid filter (used only to check the particles, where the density is wide enough for its cells).
  - `scores.jl`: errors, spread, CRPS, ranks, bootstrap intervals.
- `experiments/`: one script per question.
  - `triggers.jl`: what triggers a large slip event?
  - `noise_type.jl`: can observations of slip velocity show which variable the noise acts on?
  - `filters.jl`: how well do the filters recover the state and forecast, and does it matter if their model leaves out the noise?
- `checks/`: scripts behind the choices of stiffness, time step, number of particles and grid scheme.
- `test/runtests.jl`: tests.
- `results/`: full results. Short runs go to `results/smoke` and `results/trial`, which are not tracked.

### `ienkf/`
Archive of earlier work on an iterative ensemble Kalman filter. It is not part of the report, and `code/src/ienkf.jl` replaces it.

---

## Running the code

This repository uses Git LFS for figures and results. If you cloned without it, run `git lfs pull`. From `code/`:

```bash
julia --project -e "using Pkg; Pkg.instantiate()"
julia --project --threads=auto test/runtests.jl                    # under a minute
julia --project --threads=auto experiments/triggers.jl smoke       # or trial, or full
```

On a 12-core laptop a `smoke` run, which covers every setting at a tiny size, takes under a minute, and a `trial` run one to two minutes. The `full` runs have not been done. From the trials they should take about 5 minutes (`triggers`), 30 minutes (`filters`) and 3 to 4 hours (`noise_type`).

---

## Future work

- **Four-variable model.** Gualandi et al. (2023) have a fourth variable, the pore pressure. The grid filter could not handle four dimensions, but the particle filter and the ensemble Kalman filter might.
- **Smoother.** The previous code had one on the grid. The new code does not yet.

---

## Report

- Main TeX: `report/report.tex`
- Sections: `report/parts/*.tex`
- Bibliography: `report/references.bib`
- Compiled PDF: `report/report.pdf`
- Figures: `report/figures/*.pdf`, with quick-look versions in `figures/*.png`
- Corrections to the submitted version: `report/ERRATA.md`

Build with pdfLaTeX (the class file does not work with XeLaTeX or LuaLaTeX), from `report/`: `latexmk -pdf report.tex`.

---

## Disclosure and acknowledgements

I declare that the work is my own, except where acknowledgement is given. I used contextual autocomplete within Zed for programming assistance and Claude (Anthropic) for broad assistance with improving clarity and structure in writing and documenting my own code.

All substantive ideas, analyses, and conclusions are my own.
