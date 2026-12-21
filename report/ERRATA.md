# Corrections to the submitted report

The report as submitted is at commit `ef36a5b`. The `submitted` branch adds later changes that let it build with pdfLaTeX. Section and equation numbers below refer to the submitted version.

## Derivation of the density propagation (Section 2, equations 13–18)

- The delta function was integrated without first being written in the variable of integration, so the step to the change-of-variables formula did not follow. The corrected text writes it as a delta function in the previous state, which produces the Jacobian of the inverse flow.
- The equation for the log-Jacobian was given without a derivation, and with an inconsistent time direction. It now follows from the variational equation of the backward flow and Jacobi's formula.
- The result was attributed to Liouville's theorem. The system is dissipative, so the relevant result is the Abel–Jacobi–Liouville formula.
- The code implemented the correct formula, so the deterministic results do not change.

## Claims withdrawn

- "Noise on slow fault-state variables damages forecast skill more than equivalent noise on slip velocity." This rested on one realisation per case. In both SDE cases the truth left the grid, and the noise on x₂ and x₃ was a single shared increment that largely cancels in the slip-velocity equation. The experiment cannot settle the question: in 120 replicates, noise weak enough to keep the truth on the grid was too weak to affect the forecast. A separate test without the filter does show that noise on x₂ and x₃ separates trajectories sooner than equal relative noise on x₁, mostly through the shear stress x₂. That is a weaker statement than the original, and is now reported as such.
- "Exact" filtering. The formula is exact. Its evaluation on the grid adds more spread than the stochastic forcing.
- That the forecasts approach a Lyapunov limit. The Lyapunov time is a scale and not a limit, and the forecast horizons are set mainly by the grid.
- That unobserved creep is the main limit on earthquake prediction.
- Correlation dimension 1.507. The automatic fit chose a range (ε = 0.08–0.53) where the slope is not level. Longer runs give 1.893 ± 0.009 at small ε, where it is. Becker (2000) reported about 1.9.

## Errors of description

- The SDE truths included radiation damping (ν = 1e-3), which the forward model does not. With it and no noise the system is periodic, not chaotic.
- A z-score standard deviation above 1 means over-confidence. The report said the opposite.
- "Tracking skill" is a calibration score (mean 0.5 when calibrated) and not a measure of accuracy. Root-mean-square errors are now given.
- Chaos occupies a narrow band of spring stiffness, about 0.8517 to 0.8550, and κ′ = 0.8544 lies near its upper edge and not well inside it.
- The 1/e lag (6.0) is shorter than the zero crossing (9.2), so it is the less conservative Theiler window. The sensitivity sweep started at 149 time units and did not cover either.
- The mean z-score of a calibrated Gaussian forecast is 0.798 and not 1, so those horizons are 149, 122 and 77 time units.
- The figures drew the true state, without noise, and labelled it as observations. They now show the noisy observations.
- Gualandi et al. (2023) apply noise to shear stress and normal stress. They do not compare it with noise on slip velocity, so the report's result could not be consistent with theirs on that point.

Several citations were also corrected or removed, including one that did not resolve.
