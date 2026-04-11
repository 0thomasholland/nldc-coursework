# Report on Deterministic and Stochastic Chaos
**Summary:**

**Plain language summary:**

**Keywords:** Friction; Non-linear differential equations; Bayesian inference; Instability analysis; Probabilistic forecasting; Earthquake interaction, forecasting, and prediction.

## Aims

The primary aim of this project is to investigate the chaotic dynamics of friction and earthquake interactions using non-linear differential equations. This includes applying Bayesian inference for parameter estimation and exploring probabilistic forecasting methods for system predictability.

## Outcomes

* A comprehensive analysis detailing deterministic and stochastic behaviours in chaotic systems.
* Implementation of Bayesian inference on deterministic and stochastic differential equations (SDEs).
* Evaluation of system predictability, bifurcation, and event forecasting capabilities.

## Key references

- Becker, Thorsten W. ‘Deterministic Chaos in Two State-Variable Friction Sliders and the Effect of Elastic Interactions’. In Geophysical Monograph Series, vol. 120, edited by John B. Rundle, Donald L. Turcotte, and William Klein. American Geophysical Union, 2000. https://doi.org/10.1029/GM120p0005.
- Gualandi, A., D. Faranda, C. Marone, M. Cocco, and G. Mengaldo. ‘Deterministic and Stochastic Chaos Characterize Laboratory Earthquakes’. Earth and Planetary Science Letters 604 (February 2023): 117995. https://doi.org/10.1016/j.epsl.2023.117995.

## Code structure

The code is structured as follows:

* `code/`: Contains all Julia source code and project environments (`Project.toml`, `Manifest.toml`).
  * `src/`: Core functions and reusable code.
  * `data/`: Datasets used for inference and analysis.
  * `*.jl`: Top-level analysis scripts such as:
    * `deterministic_analysis.jl` & `sde_analysis.jl`: Core dynamical system analysis.
    * `bayes_deterministic.jl` & `bayes_sde_truth.jl`: Bayesian inference implementations.
    * `bifurcation.jl`: Instability and bifurcation analysis.
    * `event_forecasting.jl` & `predictability.jl`: Probabilistic forecasting models.



All the figures are outputted to `report/figures/` as .pdf files for use in the report and to `figures/` as .png files for quick reference.

## Disclosure and Acknowledgements

I declare that the work is my own, except where acknowledgement is given. I used contextual autocomplete within Zed for programming and Claude (Anthropic) for broad assists with improving clarity and structure in writing as well as documenting my own code.

All substantive ideas, analyses, and conclusions are my own.

<!--I would like to thank Adriano Gualandi for his help in understanding Becker 2000 paper as well as some context to his 2023 paper. I would like to thank him for providing some useful feedback at the start of the work. I would like to thank X, Y, and Z, for reading and providing feedback on the report.-->
