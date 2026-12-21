# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

struct SpringSliderParams
    β₁::Float64
    β₂::Float64
    ρ::Float64
    κ::Float64
    v₀::Float64
    σ::Float64   # noise amplitude (0 for deterministic)
    ν::Float64   # radiation damping (0 for quasistatic)
end

"""
    compute_kappa(β₁, β₂, ρ, κ_prime)

Compute the physical stiffness κ from the dimensionless ratio κ' and the two
critical stiffness values derived from the friction parameters.

κ_cr^(1) = β₁ - 1
κ_cr^(2) = [κ_cr^(1) + ρ(2β₁ + (β₂-1)(2+ρ)) + √(4ρ²(κ_cr^(1)+β₂) + (κ_cr^(1)+ρ²(β₂-1))²)] / [2(1+ρ)]
κ = κ' × κ_cr^(2)
"""
function compute_kappa(β₁, β₂, ρ, κ_prime)
    κ1 = β₁ - 1
    num = κ1 + ρ * (2β₁ + (β₂ - 1) * (2 + ρ)) +
          sqrt(4ρ^2 * (κ1 + β₂) + (κ1 + ρ^2 * (β₂ - 1))^2)
    κ2 = num / (2 * (1 + ρ))
    return κ_prime * κ2
end

"""
    make_params(; β₁=1.0, β₂=0.84, ρ=0.048, κ_prime=0.8544, v₀=1.0, σ=0.0)

Construct a `SpringSliderParams` with κ computed from the critical stiffness formula.
"""
function make_params(; β₁=1.0, β₂=0.84, ρ=0.048, κ_prime=0.8544, v₀=1.0, σ=0.0, ν=0.0)
    κ = compute_kappa(β₁, β₂, ρ, κ_prime)
    return SpringSliderParams(β₁, β₂, ρ, κ, v₀, σ, ν)
end

# ---------------------------------------------------------------------------
# ODE right-hand side
# ---------------------------------------------------------------------------

"""
    ode!(du, u, p, t)

In-place RHS for the two-state-variable spring-slider with radiation damping:

    ẋ₁ = [-κ(eˣ¹ - v₀) + eˣ¹(x₁(β₁-1) + x₂ - x₃) + ρeˣ¹(β₂x₁ + x₃)] / (1 + νeˣ¹)
    ẋ₂ = -κ(eˣ¹ - v₀) - νeˣ¹ẋ₁
    ẋ₃ = -ρeˣ¹(β₂x₁ + x₃)

ν=0 recovers the quasistatic limit. The denominator (1 + νeˣ¹) bounds velocity
growth during slip events, preventing divergence (Rice 1993).
"""
function ode!(du, u, p::SpringSliderParams, t)
    x₁, x₂, x₃ = u[1], u[2], u[3]
    (; β₁, β₂, ρ, κ, v₀, ν) = p
    ex = exp(x₁)                   # slip velocity: V = V₀ eˣ¹
    spring = κ * (ex - v₀)         # spring force: κ(V - V₀)
    A = -spring + ex * (x₁ * (β₁ - 1) + x₂ - x₃) + ρ * ex * (β₂ * x₁ + x₃)  # numerator of ẋ₁
    D = 1 + ν * ex                 # radiation damping denominator (D=1 when ν=0)
    du[1] = A / D
    du[2] = -spring - ν * ex * du[1]
    du[3] = -ρ * ex * (β₂ * x₁ + x₃)
    return nothing
end

"""
    ode_neg!(du, u, p, t)

Negated RHS for backward integration: `du = -f(u)`.
"""
function ode_neg!(du, u, p::SpringSliderParams, t)
    ode!(du, u, p, t)
    du[1] = -du[1]
    du[2] = -du[2]
    du[3] = -du[3]
    return nothing
end

# ---------------------------------------------------------------------------
# Jacobian  ∂f/∂x  (analytical)
# ---------------------------------------------------------------------------

"""
    jacobian_f(u, p) -> SMatrix{3,3,Float64}

Analytical Jacobian of the ODE right-hand side with radiation damping ν.

With D = 1 + νeˣ¹ and ẋ₁ = A/D:

J₁₁ = (J₁₁⁰ - νeˣ¹ẋ₁) / D,   J₁₂ = eˣ¹/D,   J₁₃ = eˣ¹(ρ-1)/D
J₂₁ = J₂₁⁰ - νeˣ¹(ẋ₁ + J₁₁),  J₂₂ = -νe²ˣ¹/D,  J₂₃ = -νe²ˣ¹(ρ-1)/D
J₃₁ = -ρeˣ¹(β₂(1+x₁) + x₃),   J₃₂ = 0,          J₃₃ = -ρeˣ¹

where J₁₁⁰ = eˣ¹[-κ + (1+x₁)(β₁-1) + x₂ - x₃ + ρβ₂(1+x₁) + ρx₃] and
J₂₁⁰ = -κeˣ¹ are the quasistatic terms. ν=0 recovers the original Jacobian.
"""
function jacobian_f(u, p::SpringSliderParams)
    x₁, x₂, x₃ = u[1], u[2], u[3]
    (; β₁, β₂, ρ, κ, v₀, ν) = p
    ex = exp(x₁)
    # Quasistatic Jacobian entries
    J11_qs = ex * (-κ + (1 + x₁) * (β₁ - 1) + x₂ - x₃ + ρ * β₂ * (1 + x₁) + ρ * x₃)
    J21_qs = -κ * ex
    J31 = -ρ * ex * (β₂ * (1 + x₁) + x₃)
    J33 = -ρ * ex
    # Radiation damping correction
    D = 1 + ν * ex
    A = -κ * (ex - v₀) + ex * (x₁ * (β₁ - 1) + x₂ - x₃) + ρ * ex * (β₂ * x₁ + x₃)
    dx1 = A / D
    J11 = (J11_qs - ν * ex * dx1) / D
    J12 = ex / D
    J13 = ex * (ρ - 1) / D
    J21 = J21_qs - ν * ex * (dx1 + J11)
    J22 = -ν * ex * J12     # = -νe²ˣ¹/D
    J23 = -ν * ex * J13     # = -νe²ˣ¹(ρ-1)/D
    return @SMatrix [J11 J12 J13;
        J21 J22 J23;
        J31 0.0 J33]
end

"""
    trace_jac(u, p) -> Float64

Scalar trace of the Jacobian: tr(∂f/∂x) = J₁₁ + J₂₂ + J₃₃.
Used for Jacobian determinant tracking in the DA prediction step.

With radiation damping D = 1 + νeˣ¹:
    J₁₁ = (J₁₁⁰ - νeˣ¹ẋ₁) / D
    J₂₂ = -νe²ˣ¹ / D
    J₃₃ = -ρeˣ¹
"""
function trace_jac(u, p::SpringSliderParams)
    x₁, x₂, x₃ = u[1], u[2], u[3]
    (; β₁, β₂, ρ, κ, v₀, ν) = p
    ex = exp(x₁)
    J11_qs = ex * (-κ + (1 + x₁) * (β₁ - 1) + x₂ - x₃ + ρ * β₂ * (1 + x₁) + ρ * x₃)
    D = 1 + ν * ex
    A = -κ * (ex - v₀) + ex * (x₁ * (β₁ - 1) + x₂ - x₃) + ρ * ex * (β₂ * x₁ + x₃)
    dx1 = A / D
    J11 = (J11_qs - ν * ex * dx1) / D
    J22 = -ν * ex * ex / D
    J33 = -ρ * ex
    # NOTE: When ν=0 (quasistatic limit used by the DA forward model), J22=0
    # because ẋ₂ = -κ(eˣ¹ - v₀) depends only on x₁, so ∂ẋ₂/∂x₂ = 0.
    # The trace then reduces to J₁₁ + J₃₃, as used in the augmented backward ODE.
    return J11 + J22 + J33
end

# ---------------------------------------------------------------------------
# Out-of-place static ODE functions for SVector (zero-allocation solves)
# ---------------------------------------------------------------------------

"""
    ode_static(u::SVector{3,Float64}, p, t) -> SVector{3,Float64}

Out-of-place ODE for use with StaticArrays. Identical physics to `ode!`.
"""
function ode_static(u::SVector{3,Float64}, p::SpringSliderParams, t)
    x₁, x₂, x₃ = u[1], u[2], u[3]
    (; β₁, β₂, ρ, κ, v₀, ν) = p
    ex = exp(x₁)
    spring = κ * (ex - v₀)
    A = -spring + ex * (x₁ * (β₁ - 1) + x₂ - x₃) + ρ * ex * (β₂ * x₁ + x₃)
    D = 1 + ν * ex
    du1 = A / D
    du2 = -spring - ν * ex * du1
    du3 = -ρ * ex * (β₂ * x₁ + x₃)
    return SVector(du1, du2, du3)
end

"""
    aug_backward_static(u::SVector{4,Float64}, p, t) -> SVector{4,Float64}

Out-of-place backward augmented ODE (state + logJ) for static solver path.
"""
function aug_backward_static(u::SVector{4,Float64}, p_sys::SpringSliderParams, t)
    x1, x2, x3 = u[1], u[2], u[3]
    (; β₁, β₂, ρ, κ, v₀) = p_sys
    ex = exp(x1)
    spring = κ * (ex - v₀)
    du1 = spring - ex * (x1 * (β₁ - 1) + x2 - x3) - ρ * ex * (β₂ * x1 + x3)
    du2 = spring
    du3 = ρ * ex * (β₂ * x1 + x3)
    J11 = ex * (-κ + (1 + x1) * (β₁ - 1) + x2 - x3 + ρ * β₂ * (1 + x1) + ρ * x3)
    J33 = -ρ * ex
    du4 = -(J11 + J33)
    return SVector(du1, du2, du3, du4)
end

"""
    aug_forward_static(u::SVector{4,Float64}, p, t) -> SVector{4,Float64}

Out-of-place forward augmented ODE (state + logJ) for static solver path.
"""
function aug_forward_static(u::SVector{4,Float64}, p_sys::SpringSliderParams, t)
    x1, x2, x3 = u[1], u[2], u[3]
    (; β₁, β₂, ρ, κ, v₀) = p_sys
    ex = exp(x1)
    spring = κ * (ex - v₀)
    du1 = -spring + ex * (x1 * (β₁ - 1) + x2 - x3) + ρ * ex * (β₂ * x1 + x3)
    du2 = -spring
    du3 = -ρ * ex * (β₂ * x1 + x3)
    J11 = ex * (-κ + (1 + x1) * (β₁ - 1) + x2 - x3 + ρ * β₂ * (1 + x1) + ρ * x3)
    J33 = -ρ * ex
    du4 = J11 + J33
    return SVector(du1, du2, du3, du4)
end

# ---------------------------------------------------------------------------
# SDE diffusion
# ---------------------------------------------------------------------------

"""
    sde_diffusion!(du, u, p, t)

Additive noise on x₁ only (log slip velocity):
    du = [σ, 0, 0]
"""
function sde_diffusion!(du, u, p::SpringSliderParams, t)
    du[1] = p.σ
    du[2] = 0.0
    du[3] = 0.0
    return nothing
end

"""
    sde_diffusion_x23!(du, u, p, t)

Additive noise on the shear stress x₂ and the friction state x₃:
    du = [0, σ, σ]

Used with the default (diagonal) noise, x₂ and x₃ get independent Wiener processes.
Do not pass `noise_rate_prototype=zeros(3)`: that gives both the same increment, which
nearly cancels in ẋ₁, where they enter as x₂ − (1−ρ)x₃.

Gualandi et al. (2023) force their stress y (≡ x₂) and pore pressure u. This model has
no u, so noise on x₃ is a different choice, not a reproduction of theirs.
"""
function sde_diffusion_x23!(du, u, p::SpringSliderParams, t)
    du[1] = 0.0
    du[2] = p.σ
    du[3] = p.σ
    return nothing
end

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

"""
    find_local_maxima(x1) -> Vector{Float64}

Return values at local maxima of `x1` (for bifurcation diagrams).
"""
function find_local_maxima(x1::AbstractVector)
    maxima = Float64[]
    for i in 2:length(x1)-1
        if x1[i] > x1[i-1] && x1[i] >= x1[i+1]
            push!(maxima, x1[i])
        end
    end
    return maxima
end

"""
    nearest_idx(t_arr, t_target) -> Int

Binary search for the index in `t_arr` closest to `t_target`.
"""
function nearest_idx(t_arr, t_target)
    lo, hi = 1, length(t_arr)
    while hi - lo > 1
        mid = (lo + hi) ÷ 2
        t_arr[mid] <= t_target ? (lo = mid) : (hi = mid)
    end
    return abs(t_arr[lo] - t_target) <= abs(t_arr[hi] - t_target) ? lo : hi
end
