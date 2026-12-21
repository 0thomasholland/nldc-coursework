# ---------------------------------------------------------------------------
# Lyapunov spectrum via QR re-orthonormalisation
# ---------------------------------------------------------------------------

"""
    lyapunov_spectrum(p; tspan=(0.0,4000.0), u0=[0.05,0.0,0.0], dt_reortho=1.0,
                      transient=400.0, abstol=1e-10, reltol=1e-10)
    -> (λ, t_conv)

Compute the three Lyapunov exponents of the spring-slider system by
co-integrating the ODE and the 3×3 tangent frame Q (column-orthonormal),
performing QR re-orthonormalisation at every `dt_reortho` time units.

Returns:
- `λ`: SVector{3} of Lyapunov exponents in descending order
- `λ_history`: matrix (n_steps × 3) of running estimates

Algorithm (Benettin et al. 1980):
  1. Augmented state: [x (3); vec(Q) (9)], Q = I initially
  2. Between re-orthonormalisations: dQ/dt = J(x) Q  (tangent evolution)
  3. At each re-orthonormalisation: QR-decompose Q,
     accumulate Σᵢ log|Rᵢᵢ|, reset Q ← Qnew (orthonormal columns)
  4. Lyapunov exponents = Σᵢ / total_time (post-transient)
"""
function lyapunov_spectrum(p;
    tspan=(0.0, 4000.0),
    u0=[0.05, 0.0, 0.0],
    dt_reortho=1.0,
    transient=400.0,
    abstol=1e-10,
    reltol=1e-10)
    # Augmented RHS: state x (3) + tangent frame Q stored column-major as flat vector (9)
    # u = [x₁, x₂, x₃, Q₁₁, Q₂₁, Q₃₁, Q₁₂, Q₂₂, Q₃₂, Q₁₃, Q₂₃, Q₃₃]
    function aug_ode!(du, u, p, t)
        x = @view u[1:3]
        Q = reshape(@view(u[4:12]), 3, 3)   # column-major: u[4:6]=col1, u[7:9]=col2, u[10:12]=col3
        dQ = reshape(@view(du[4:12]), 3, 3)
        # ODE part
        ode!(du, u, p, t)    # fills du[1:3]
        # Tangent: dQ/dt = J(x) * Q
        J = jacobian_f(x, p)
        mul!(dQ, J, Q)
        return nothing
    end

    # Initial augmented state: x0 concat with vec(I)
    u_aug0 = vcat(float.(u0), vec(Matrix{Float64}(I, 3, 3)))

    t_current = tspan[1]
    t_end = tspan[2]
    u_aug = copy(u_aug0)

    log_R_sum = zeros(3)
    total_time = 0.0
    λ_history = Float64[]
    step_count = 0

    # Template problem — reuse with remake to avoid per-step allocation
    prob_lyap = ODEProblem(aug_ode!, u_aug, (t_current, min(t_current + dt_reortho, t_end)), p)

    n_steps_lyap = ceil(Int, (t_end - tspan[1]) / dt_reortho)
    prog_lyap = Progress(n_steps_lyap, 1, "  Lyapunov spectrum: ")

    while t_current < t_end - 1e-10
        t_next = min(t_current + dt_reortho, t_end)
        prob_lyap = remake(prob_lyap; u0=u_aug, tspan=(t_current, t_next))
        sol = solve(prob_lyap, Vern9(); abstol, reltol, save_everystep=false)
        u_aug = sol.u[end]

        # Re-orthonormalise the tangent frame (use @view to avoid slice allocation)
        Q = reshape(@view(u_aug[4:12]), 3, 3)
        Qnew, R = qr(Q)

        # Accumulate log|Rᵢᵢ| for Benettin's algorithm (skip transient warm-up)
        if t_next > transient
            for i in 1:3
                log_R_sum[i] += log(abs(R[i, i]))
            end
            total_time += (t_next - max(t_current, transient))
            step_count += 1
            push!(λ_history, log_R_sum[1] / total_time,
                log_R_sum[2] / total_time,
                log_R_sum[3] / total_time)
        end

        # Write orthonormalised Q back in-place using column-major layout:
        # col c starts at index 3 + (c-1)*3, row r offsets by r within that column
        for col in 1:3, row in 1:3
            u_aug[3+(col-1)*3+row] = Qnew[row, col]
        end
        t_current = t_next
        next!(prog_lyap)
    end

    λ = log_R_sum ./ total_time
    λ_history_mat = reshape(λ_history, 3, step_count)'
    return λ, λ_history_mat
end

"""
    kaplan_yorke_dim(λ) -> Float64

Kaplan-Yorke (Lyapunov) dimension from a sorted (descending) Lyapunov spectrum.

    D_KY = j + Σᵢ₌₁ʲ λᵢ / |λⱼ₊₁|

where j is the largest index such that Σᵢ₌₁ʲ λᵢ ≥ 0.
"""
function kaplan_yorke_dim(λ)
    λs = sort(λ; rev=true)
    cumsum_λ = cumsum(λs)
    j = findlast(x -> x >= 0, cumsum_λ)
    j === nothing && return 0.0
    j == length(λs) && return float(length(λs))
    return j + cumsum_λ[j] / abs(λs[j+1])
end
