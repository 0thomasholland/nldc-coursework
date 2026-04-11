Exsisting work:
- Van Dinther et al. 2019 and Kowalczyk et al. 2023: apply EnKF to rate and state frinction systems, but sue perfect model experiments and Gaussina posterior approxiamtions
- Kaveh, Avouac & Stuart (2025): machine-learned reduced-order model with EnKF for chaotic earthquake sequences, again assuming Gaussian statistics 
- broader DA literature has identified non-Gaussian posteriors as a problem for EnKF in seismic cycle transitions, motivating mixture and particle flow filters, but these are still ensemble-based approximations
- Grid-based exact Bayesian methods (e.g. GBEES) exist in the signal processing literature but have not been applied to rate-and-state friction systems


What i am doing differently:
- exact grid-based push-forward rather than an ensemble approximation, preserving the full non-Gaussian PDF structure — only tractable for this low-dimensional system, but gives a qualitatively cleaner picture of posterior evolution under chaos
- explicitly constructs a deterministic/stochastic model mismatch by assimilating against SDE truth with a deterministic forward model, making model error a direct object of study rather than absorbing it implicitly through ensemble inflation
- Addresses reanalysis (backward propagation of the posterior to recover the initial state), which is absent from the earthquake DA literature, connecting to Al-Attar’s framework and Gualandi et al. 2023’s characterisation of the system as a random attractor


# Work log
