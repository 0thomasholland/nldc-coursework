
                     ______  _       _____    ______
                    |  ___ \| |     (____ \  / _____)                ▒▒
                    | |   | | |      _   \ \| /                      ▒▒
                    | |   | | |     | |   | | |                      ▒▒
                    | |   | | |_____| |__/ /| \_____                 ▒▒
                    |_|   |_|_______)_____/  \______)                ▒▒
                                                                     ▒▒
        ______                                              _        ▒▒
       / _____)                                            | |       ▒▒
      | /      ___  _   _  ____ ___  ____ _ _ _  ___   ____| |  _    ▒▒
      | |     / _ \| | | |/ ___)___)/ _  ) | | |/ _ \ / ___) | / )   ▒▒
      | \____| |_| | |_| | |  |___ ( (/ /| | | | |_| | |   | |< (    ▒▒
       \______)___/ \____|_|  (___/ \____)\____|\___/|_|   |_| \_)   ▒▒
                                                                     ▒▒
     ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒
     ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒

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

<p align="center">
  <img src="https://github.com/0thomasholland/nldc-coursework/blob/main/.figures/code_example.png?raw=true" width="49%">
  <img src="https://github.com/0thomasholland/nldc-coursework/blob/main/figures/fig5_bayes_sde_assimilation_x123.png?raw=true" width="49%">
</p>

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

## Getting started

### Cloning

The repo uses Git LFS for large files (JLD2 datasets, figures). Make sure you have [Git LFS installed](https://git-lfs.com) (e.g. for macOS `brew install git-lfs`) before cloning:

```bash
git lfs install
git clone https://github.com/0thomasholland/nldc-coursework.git
```
or
```bash
git clone git@github.com:0thomasholland/nldc-coursework.git
```

If you've already cloned without LFS, run `git lfs pull` to fetch the tracked files.
### Julia environment

The project uses a pinned Julia environment. From the code/ directory, instantiate it with:
```bash
julia --project=. -e "using Pkg; Pkg.instantiate()"
```

Scripts can then be run from code/ as, for example:
```bash
julia --project --threads=auto compute_1_deterministic.jl
```

However, all the scripts can be run in the correct order via a single bash script:

```bash
cd code
chmod +x ./run.sh
./run.sh
```

But this takes on order of ~ 20-30 mins (M2 Pro).

## Disclosure and Acknowledgements

I declare that the work is my own, except where acknowledgement is given. I used contextual autocomplete within Zed for programming and Claude (Anthropic) for broad assists with improving clarity and structure in writing as well as documenting my own code.

All substantive ideas, analyses, and conclusions are my own.

<!--I would like to thank Adriano Gualandi for his help in understanding Becker 2000 paper as well as some context to his 2023 paper. I would like to thank him for providing some useful feedback at the start of the work. I would like to thank X, Y, and Z, for reading and providing feedback on the report.-->
