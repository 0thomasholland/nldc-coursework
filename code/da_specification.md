# Data Assimilation Specification: Spring-Slider SDE System

## 1. State-Space Formulation

### 1.1 Dynamical Model

The continuous-time state vector is $\mathbf{x} = (x_1, x_2, x_3)^\top \in \mathbb{R}^3$.

The deterministic skeleton is:

$$\dot{x}_1 = \frac{-\kappa(e^{x_1} - v_0) + e^{x_1}[x_1(\beta_1 - 1) + x_2 - x_3] + \rho e^{x_1}(\beta_2 x_1 + x_3)}{1 + \nu e^{x_1}}$$

$$\dot{x}_2 = -\kappa(e^{x_1} - v_0) - \nu e^{x_1} \dot{x}_1$$

$$\dot{x}_3 = -\rho e^{x_1}(\beta_2 x_1 + x_3)$$

Write this compactly as $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x})$.

### 1.2 Stochastic Cases

**Case 1** — additive noise on $x_1$:

$$d\mathbf{x} = \mathbf{f}(\mathbf{x})\, dt + \boldsymbol{\sigma}_1\, dW_t, \qquad \boldsymbol{\sigma}_1 = \sigma \mathbf{e}_1$$

$$\mathbf{Q}_1 = \sigma^2 \mathbf{e}_1 \mathbf{e}_1^\top = \mathrm{diag}(\sigma^2, 0, 0)$$

**Case 2** — additive noise on $x_2$ and $x_3$:

$$d\mathbf{x} = \mathbf{f}(\mathbf{x})\, dt + \boldsymbol{\Sigma}_2\, d\mathbf{W}_t, \qquad \boldsymbol{\Sigma}_2 = \mathrm{diag}(0, \sigma_2, \sigma_3)$$

$$\mathbf{Q}_2 = \mathrm{diag}(0, \sigma_2^2, \sigma_3^2)$$

In both cases the noise is integrated additively over each DA cycle of length $\Delta t$.

### 1.3 Observation Model

Observations arrive at discrete times $t_k = k \Delta t$:

$$y_k = \mathbf{H} \mathbf{x}(t_k) + \varepsilon_k, \qquad \varepsilon_k \sim \mathcal{N}(0, R)$$

where $\mathbf{H} = \mathbf{e}_1^\top = [1, 0, 0]$ and $R = \sigma_\mathrm{obs}^2$ is a scalar.

Note: $\mathbf{H}$ is linear, which activates the decoupling theorem in the IEnKF-Q.

### 1.4 Model Noise Ensemble

The model noise ensemble $\mathbf{A}^q \in \mathbb{R}^{3 \times m_q}$ satisfies:

$$\mathbf{A}^q (\mathbf{A}^q)^\top = \mathbf{Q}$$

**Case 1**: $m_q = 1$, $\mathbf{A}^q = \sigma \mathbf{e}_1$.

**Case 2**: $m_q = 2$, $\mathbf{A}^q = [\sigma_2 \mathbf{e}_2,\; \sigma_3 \mathbf{e}_3]$.

Since $n = 3$, full rank is achievable with $m_q \leq 3$. Use $m_q = n = 3$ if you want $\mathbf{A}^q$ to span all of $\mathbf{Q}$ exactly in all cases (consistent with the paper's recommendation).

---

## 2. Notation and Ensemble Conventions

Following Sakov et al. (2017), for ensemble $\mathbf{E} \in \mathbb{R}^{n \times m}$:

$$\bar{\mathbf{x}} = \mathbf{E} \mathbf{1}/m$$

$$\mathbf{A} = \frac{\mathbf{E} - \bar{\mathbf{x}} \mathbf{1}^\top}{\sqrt{m-1}}$$

so that $\mathbf{P} = \mathbf{A}\mathbf{A}^\top$.

The centring projector is $\boldsymbol{\Pi} = \mathbf{I} - \mathbf{1}\mathbf{1}^\top/m$.

---

## 3. Forward Model Operator

Define $\mathcal{M}: \mathbb{R}^{3 \times m} \to \mathbb{R}^{3 \times m}$ as column-wise SDE/ODE integration over $[t_{k-1}, t_k]$.

For Case 1, the SDE is integrated for each ensemble member independently (additive noise injected during integration).

For Case 2, the ODE skeleton is integrated (noise enters via $\mathbf{A}^q$ in the analysis step, not during propagation — consistent with the paper's approach of adding noise after integration).

---

## 4. IEnKF-Q: Transform Variant

### 4.1 Overview

The IEnKF-Q minimises the cost function:

$$J(\mathbf{u}, \mathbf{v}) = \frac{1}{2}\mathbf{u}^\top \mathbf{u} + \frac{1}{2}\mathbf{v}^\top \mathbf{v} + \frac{1}{2}\|y_k - H(\mathbf{x}_2(\mathbf{u}, \mathbf{v}))\|^2_{R^{-1}}$$

where:

$$\mathbf{x}_2(\mathbf{u}, \mathbf{v}) = \mathcal{M}(\mathbf{x}_1^a + \mathbf{A}_1^a \mathbf{u}) + \mathbf{A}^q \mathbf{v}$$

Concatenating $\mathbf{w} = (\mathbf{u}^\top, \mathbf{v}^\top)^\top$ and $\mathbf{A} = [\mathcal{M}\mathbf{A}_1^a,\; \mathbf{A}^q]$, the Gauss-Newton step is:

$$\mathbf{w}^{i+1} - \mathbf{w}^i = \mathbf{D}^i \left\{ (\mathbf{H}^i \mathbf{A}^i)^\top R^{-1} [y_k - H(\mathbf{x}_2^i)] - \mathbf{w}^i \right\}$$

$$\mathbf{D}^i = \left[\mathbf{I} + (\mathbf{H}^i \mathbf{A}^i)^\top R^{-1} \mathbf{H}^i \mathbf{A}^i\right]^{-1}$$

Since $R$ is a scalar here, $R^{-1}$ is just $1/\sigma_\mathrm{obs}^2$.

Since $\mathbf{H}$ is linear and $n = 3$, $\mathbf{H}^i \mathbf{A}^i$ reduces to extracting the first row of $\mathbf{A}^i$.

### 4.2 Full Algorithm (Transform Variant)

**Inputs**: analysis ensemble $\mathbf{E}_1^a \in \mathbb{R}^{3 \times m}$, noise ensemble $\mathbf{A}^q \in \mathbb{R}^{3 \times m_q}$, observation $y_k \in \mathbb{R}$, observation variance $R$, convergence tolerance $\varepsilon$

**Output**: forecast ensemble $\mathbf{E}_2^a \in \mathbb{R}^{3 \times m}$

---

**Step 1: Initialise**

$$\bar{\mathbf{x}}_1^a = \mathbf{E}_1^a \mathbf{1}/m$$

$$\mathbf{A}_1^a = (\mathbf{E}_1^a - \bar{\mathbf{x}}_1^a \mathbf{1}^\top) / \sqrt{m-1}$$

$$\mathbf{D} \leftarrow \mathbf{I}_{(m+m_q)}, \qquad \mathbf{w} \leftarrow \mathbf{0}_{m+m_q}$$

---

**Step 2: Gauss-Newton iteration — repeat until $\|\Delta \mathbf{w}\| < \varepsilon$**

2a. Extract smoothing transform and update ensemble at $t_1$:

$$\mathbf{T} = (\mathbf{D}_{1:m,\, 1:m})^{1/2}$$

$$\mathbf{x}_1 = \bar{\mathbf{x}}_1^a + \mathbf{A}_1^a \mathbf{w}_{1:m}$$

$$\mathbf{E}_1 = \mathbf{x}_1 \mathbf{1}^\top + \mathbf{A}_1^a \mathbf{T} \sqrt{m-1}$$

2b. Propagate ensemble forward:

$$\mathbf{E}_2 = \mathcal{M}(\mathbf{E}_1)$$

$$\bar{\mathbf{x}}_2 = \mathbf{E}_2 \mathbf{1}/m$$

2c. Compute current state estimate at $t_2$:

$$\mathbf{x}_2 = \bar{\mathbf{x}}_2 + \mathbf{A}^q \mathbf{w}_{m+1:m+m_q}$$

2d. Compute joint observation anomaly matrix $\mathbf{H}\mathbf{A}^i \in \mathbb{R}^{1 \times (m + m_q)}$:

$$\mathbf{H}\mathbf{A}_2 = \mathbf{H} \cdot \mathbf{E}_2\, \boldsymbol{\Pi}\, \mathbf{T}^{-1} / \sqrt{m-1}$$

$$\mathbf{H}\mathbf{A}^q = \mathbf{H} \cdot \left(\mathbf{E}_2 \mathbf{1}\mathbf{1}^\top/m + \mathbf{A}^q \sqrt{m_q - 1}\right) \boldsymbol{\Pi}_{m_q} / \sqrt{m_q - 1}$$

$$\mathbf{H}\mathbf{A} = [\mathbf{H}\mathbf{A}_2,\; \mathbf{H}\mathbf{A}^q] \in \mathbb{R}^{1 \times (m+m_q)}$$

Since $\mathbf{H} = \mathbf{e}_1^\top$, these operations reduce to extracting the first-row components only.

2e. Gradient and inverse Hessian:

$$\nabla J = \mathbf{w} - (\mathbf{H}\mathbf{A})^\top R^{-1} [y_k - \mathbf{H}\mathbf{x}_2]$$

$$\mathbf{D} = \left[\mathbf{I} + (\mathbf{H}\mathbf{A})^\top R^{-1} (\mathbf{H}\mathbf{A})\right]^{-1}$$

Note: since $\mathbf{H}\mathbf{A} \in \mathbb{R}^{1 \times (m+m_q)}$, the Woodbury identity gives $\mathbf{D} = \mathbf{I} - (\mathbf{H}\mathbf{A})^\top [R + (\mathbf{H}\mathbf{A})(\mathbf{H}\mathbf{A})^\top]^{-1} (\mathbf{H}\mathbf{A})$, which collapses to scalar arithmetic since $p = 1$.

2f. Update:

$$\Delta \mathbf{w} = -\mathbf{D} \nabla J$$

$$\mathbf{w} \leftarrow \mathbf{w} + \Delta \mathbf{w}$$

---

**Step 3: Compute analysed anomalies at $t_2$**

$$\mathbf{A}_2 = \mathbf{E}_2\, \boldsymbol{\Pi}\, \mathbf{T}^{-1}$$

$$\mathbf{A} = [\mathbf{A}_2 / \sqrt{m-1},\; \mathbf{A}^q]\, \mathbf{D}^{1/2}$$

**Step 4: Ensemble size reduction** — from $m + m_q$ to $m$ columns

Compute SVD of $\mathbf{A}$: $\mathbf{A} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^\top$. Retain the $m-1$ largest singular values and corresponding left singular vectors. Use the remaining degree of freedom to ensure the ensemble is zero-mean. Optionally apply a random mean-preserving orthogonal rotation to improve Gaussianity.

$$\mathbf{A}_2^a = \mathrm{SR}(\mathbf{A},\, m)\, \sqrt{m-1}$$

**Step 5: Form output ensemble**

$$\mathbf{E}_2^a = \mathbf{x}_2 \mathbf{1}^\top + \mathbf{A}_2^a$$

---

### 4.3 Decoupled Form (Linear H, Recommended for Your System)

Since $\mathbf{H}$ is linear, the u and v iterations decouple. This is computationally and conceptually cleaner.

**Step A — Solve for u (perfect-model IEnKF with inflated observation error)**

Define the inflated scalar observation variance:

$$R_u = R + \mathbf{H} \mathbf{Q} \mathbf{H}^\top$$

For Case 1: $R_u = \sigma_\mathrm{obs}^2 + \sigma^2$

For Case 2: $R_u = \sigma_\mathrm{obs}^2$ (noise doesn't enter the observed dimension)

Run the standard IEnKF Gauss-Newton iteration using $R_u$ in place of $R$, treating the model as perfect:

$$\mathbf{u}^{i+1} - \mathbf{u}^i = \mathbf{D}^i_u \left\{(\mathbf{H}\mathbf{M}^i\mathbf{A}_1^a)^\top R_u^{-1} [y_k - \mathbf{H} \circ \mathcal{M}(\bar{\mathbf{x}}_1^a + \mathbf{A}_1^a \mathbf{u}^i)] - \mathbf{u}^i\right\}$$

$$\mathbf{D}^i_u = \left[\mathbf{I} + (\mathbf{H}\mathbf{M}^i\mathbf{A}_1^a)^\top R_u^{-1} \mathbf{H}\mathbf{M}^i\mathbf{A}_1^a\right]^{-1}$$

**Step B — Solve for v (single non-iterative step)**

$$\mathbf{v}^\star = (\mathbf{H}\mathbf{A}^q)^\top (R + \mathbf{H}\mathbf{Q}\mathbf{H}^\top)^{-1} [y_k - \mathbf{H} \circ \mathcal{M}(\mathbf{x}_1^\star)]$$

where $\mathbf{x}_1^\star = \bar{\mathbf{x}}_1^a + \mathbf{A}_1^a \mathbf{u}^\star$.

For Case 2, $\mathbf{H}\mathbf{A}^q = \mathbf{H}[\sigma_2 \mathbf{e}_2, \sigma_3 \mathbf{e}_3] = \mathbf{0}$, so $\mathbf{v}^\star = \mathbf{0}$. This makes sense: noise on $x_2, x_3$ is not observable through $\mathbf{H}$ without the iterative coupling. In this case the v update is carried implicitly through the ensemble propagation.

**Step C — Analysis state at $t_2$**

$$\mathbf{x}_2^\star = \mathcal{M}(\mathbf{x}_1^\star) + \mathbf{A}^q \mathbf{v}^\star$$

---

## 5. Bootstrap Particle Filter (Reference Implementation)

This serves as a correctness benchmark. It makes no Gaussian assumptions.

### 5.1 Algorithm

**Inputs**: particles $\{\mathbf{x}^{(j)}_{k-1}\}_{j=1}^N$, weights $\{w^{(j)}_{k-1}\}$ (uniform initially), observation $y_k$, noise case

---

**Step 1: Propagate** — for each particle $j = 1, \ldots, N$:

$$\mathbf{x}_k^{(j)} \sim p(\mathbf{x}_k \mid \mathbf{x}_{k-1}^{(j)})$$

This is one SDE integration step. For Case 1, inject noise on $x_1$ during integration. For Case 2, inject noise on $x_2, x_3$.

**Step 2: Weight update**

$$\tilde{w}_k^{(j)} = w_{k-1}^{(j)} \cdot p(y_k \mid \mathbf{x}_k^{(j)})$$

$$p(y_k \mid \mathbf{x}_k^{(j)}) = \mathcal{N}(y_k;\; x_{1,k}^{(j)},\; R)$$

$$w_k^{(j)} = \tilde{w}_k^{(j)} / \sum_l \tilde{w}_k^{(l)}$$

**Step 3: Effective sample size diagnostic**

$$N_\mathrm{eff} = \left(\sum_j (w_k^{(j)})^2\right)^{-1}$$

**Step 4: Resample** when $N_\mathrm{eff} < N/2$ — use systematic resampling (lower variance than multinomial). Reset weights to $1/N$ after resampling.

### 5.2 Systematic Resampling

Given normalised weights $\{w^{(j)}\}$ and $N$ target particles:

1. Compute cumulative weights $C_j = \sum_{l \leq j} w^{(l)}$
2. Draw $u_1 \sim \mathcal{U}(0, 1/N)$; set $u_j = u_1 + (j-1)/N$
3. For each $u_j$, select the particle index $k$ such that $C_{k-1} < u_j \leq C_k$

---

## 6. Rao-Blackwellized Particle Filter

Exploits the conditional structure: given a trajectory of $x_1$, the hidden states are analytically tractable.

### 6.1 Case 1 (Noise on $x_1$ only)

Given a particle trajectory for $x_1$, the equations for $x_2$ and $x_3$ are deterministic ODEs. No per-particle Kalman filter is needed.

Particles carry only the full state $\mathbf{x}^{(j)}$, but $x_2^{(j)}, x_3^{(j)}$ are computed by ODE integration given $x_1^{(j)}$. Diversity in $x_2, x_3$ comes entirely from diversity in $x_1$.

This reduces to a standard bootstrap PF on the full state, but the ODE structure means that per-particle $x_2, x_3$ can be recomputed without independent noise draws — they are functionals of the $x_1$ trajectory.

### 6.2 Case 2 (Noise on $x_2$ and $x_3$)

Given a particle trajectory for $x_1$, $x_3$ satisfies the linear SDE:

$$dx_3 = -\rho e^{x_1}(\beta_2 x_1 + x_3)\, dt + \sigma_3\, dW_t^{(3)}$$

which can be written as:

$$dx_3 = [-\rho e^{x_1} \beta_2 x_1 - \rho e^{x_1} x_3]\, dt + \sigma_3\, dW_t^{(3)}$$

This is a scalar linear SDE of the form $dx_3 = [a(t) + b(t) x_3]\, dt + \sigma_3\, dW_t$ with time-varying coefficients set by the particle's $x_1$ trajectory. Conditional on $x_1^{(j)}$, the distribution of $x_3$ is Gaussian: $x_3^{(j)} | x_1^{(j)} \sim \mathcal{N}(\mu_3^{(j)}, \Sigma_3^{(j)})$.

The per-particle Kalman filter for $x_3$ maintains:

- Predicted mean: $\hat{\mu}_3^{(j)} = \mu_3^{(j)} + \int_{t_{k-1}}^{t_k} [a^{(j)}(t) + b^{(j)}(t)\mu_3^{(j)}]\, dt$
- Predicted variance: $\hat{\Sigma}_3^{(j)} = F^{(j)} \Sigma_3^{(j)} (F^{(j)})^\top + \sigma_3^2 \Delta t$ where $F^{(j)} = e^{\int b^{(j)} dt}$

Since $x_2$ has no $x_2$ term in its equation, given $x_1^{(j)}$:

$$dx_2 = [-\kappa(e^{x_1} - v_0) - \nu e^{x_1} \dot{x}_1]\, dt + \sigma_2\, dW_t^{(2)}$$

This is a pure drift-plus-noise integral — $x_2^{(j)}$ conditioned on $x_1^{(j)}$ is Gaussian with analytically computed mean (quadrature over the $x_1$ trajectory) and variance $\sigma_2^2 \Delta t$.

**Per-particle state**: carry $(\mu_2^{(j)}, \Sigma_2^{(j)}, \mu_3^{(j)}, \Sigma_3^{(j)})$ alongside each $x_1^{(j)}$ particle.

**Particle weight**: the likelihood $p(y_k | x_1^{(j)}, \mu_2^{(j)}, \mu_3^{(j)})$ marginalises over $x_2, x_3$:

$$p(y_k | x_1^{(j)}) = \mathcal{N}(y_k;\; x_{1,k}^{(j)},\; R)$$

The weights depend only on $x_1^{(j)}$ since $\mathbf{H} = \mathbf{e}_1^\top$.

**Propagation of $x_1^{(j)}$**: requires sampling $x_2^{(j)}, x_3^{(j)}$ from the conditional Gaussians to drive $\dot{x}_1$ forward. At each integration substep, draw $(x_2, x_3)$ from the current conditional Gaussian for that particle.

---

## 7. Twin Experiment Protocol

### 7.1 Ground Truth Generation

- Integrate the SDE with a fine timestep (e.g. Euler-Maruyama or Milstein at $dt_\mathrm{fine} = \Delta t / 100$) using a different seed from any ensemble member
- Use a **different integrator** (e.g. Heun/RK2 for truth vs Euler for ensemble, or vice versa) to avoid inverse crime
- Spin up for $t \gg \tau_L = 199$ time units before recording (suggest 500+ units)
- Generate multiple independent truth trajectories (suggest 10-20) for statistical averaging of metrics

### 7.2 Synthetic Observations

$$y_k = x_{1,\mathrm{truth}}(t_k) + \varepsilon_k, \qquad \varepsilon_k \stackrel{\mathrm{iid}}{\sim} \mathcal{N}(0, \sigma_\mathrm{obs}^2)$$

### 7.3 Experimental Variables

| Variable | Values to test |
|---|---|
| $\sigma$ (noise magnitude) | 0.005, 0.01, 0.02 |
| $\Delta t$ (observation interval) | 2, 5, 10 time units |
| $\sigma_\mathrm{obs}$ (observation noise) | 0.01, 0.05, 0.1 |
| $m$ (ensemble / particle count) | 20, 50, 100, 200 |
| Noise case | Case 1, Case 2 |

### 7.4 Initialisation

Draw initial ensemble from a broad Gaussian centred on a point on the attractor (not the truth). Run a spinup period of at least $5\tau_L$ before recording metrics, to allow filter convergence independent of initial condition.

---

## 8. Diagnostics

### 8.1 Point Accuracy

RMSE per state component over $K$ assimilation cycles after spinup:

$$\mathrm{RMSE}_i = \sqrt{\frac{1}{K} \sum_{k=1}^K (\bar{x}_{i,k} - x_{i,k}^\mathrm{truth})^2}$$

Report separately for $x_1, x_2, x_3$.

### 8.2 Ensemble Calibration (Spread-Skill)

The ensemble should be statistically consistent with the truth. The normalised innovation:

$$\zeta_k = \frac{y_k - \mathbf{H}\bar{\mathbf{x}}_k^f}{\sqrt{\mathbf{H}\mathbf{P}_k^f \mathbf{H}^\top + R}}$$

should satisfy $\zeta_k \sim \mathcal{N}(0, 1)$ for a calibrated filter. Monitor the mean and variance of $\zeta_k$ over cycles.

### 8.3 Rank Histogram

For the particle filter and RBPF, compute rank histograms for $x_1$ to diagnose under/overdispersion.

### 8.4 Effective Sample Size (PF only)

$$N_\mathrm{eff}(t_k) = \left(\sum_j (w_k^{(j)})^2\right)^{-1}$$

Plot over time. Persistent $N_\mathrm{eff} \ll N$ indicates weight degeneracy; watch especially during slip events.

### 8.5 Continuous Ranked Probability Score

$$\mathrm{CRPS}(F, y) = \int_{-\infty}^\infty [F(z) - \mathbf{1}(z \geq y)]^2\, dz$$

For a Gaussian ensemble approximation this has an analytic form. For the PF, estimate empirically from the particle distribution.

### 8.6 IEnKF-Q Convergence

Record number of Gauss-Newton iterations per cycle. Non-convergence or excessive iterations is a diagnostic for the filter encountering the nonlinear regime the Gaussian approximation cannot handle.

---

## 9. Implementation Notes for Julia

### 9.1 SDE Integration

Use `DifferentialEquations.jl`. Recommended solvers:
- `SOSRI()` or `SRA3()` for Case 1 (Ito additive noise, adaptive)
- `Euler()` or `LambaEM()` for ensemble propagation if speed is needed
- Use a fixed fine timestep for truth generation, adaptive for ensemble

### 9.2 Matrix Square Roots

The $\mathbf{D}^{1/2}$ computation required in Steps 3 and 4 should use the symmetric (positive definite) square root via eigendecomposition: $\mathbf{D} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top \Rightarrow \mathbf{D}^{1/2} = \mathbf{V}\boldsymbol{\Lambda}^{1/2}\mathbf{V}^\top$.

Since $\mathbf{D} \in \mathbb{R}^{(m+m_q) \times (m+m_q)}$ and $m \leq 200$, $m_q \leq 3$, this is cheap.

### 9.3 Ensemble Size Reduction

Use `svd()` from `LinearAlgebra`. Retain $m-1$ columns. Apply a random mean-preserving rotation: generate random orthogonal $\mathbf{O} \in \mathbb{R}^{m \times m}$ (via QR decomposition of a random Gaussian matrix), then $\mathbf{A}_2^a \leftarrow \mathbf{A}_2^a \mathbf{O}$.

### 9.4 Scalar Observation Simplifications

Since $p = 1$ (one observation), all $p \times p$ matrix inversions are scalar divisions. The Woodbury step in $\mathbf{D}$ collapses to:

$$\mathbf{D} = \mathbf{I} - \frac{(\mathbf{H}\mathbf{A})^\top (\mathbf{H}\mathbf{A})}{R + \|\mathbf{H}\mathbf{A}\|^2}$$

This is the most numerically efficient form.

### 9.5 Parallelism

For the PF and RBPF, particle propagation is embarrassingly parallel. Use `Threads.@threads` over the particle loop. For the IEnKF-Q, the ensemble propagation $\mathbf{E}_2 = \mathcal{M}(\mathbf{E}_1)$ is also column-parallel.

---

## 10. Method Comparison Summary

| Property | Bootstrap PF | RBPF | IEnKF-Q |
|---|---|---|---|
| Handles multimodality | Yes | Yes | No |
| Handles strong nonlinearity | Yes | Yes | Partially |
| Exploits conditional linearity | No | Yes | No |
| Gaussian assumption | None | Conditional | Full |
| Recommended $N$ / $m$ | 200-1000 | 50-200 | 20-50 |
| Case 1 suitability | Reference | Optimal | Good |
| Case 2 suitability | Reference | Optimal | Good (dense obs) |
| Implementation complexity | Low | Medium | Medium |
