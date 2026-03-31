using StaticArrays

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
function make_params(; β₁=1.0, β₂=0.84, ρ=0.048, κ_prime=0.8544, v₀=1.0, σ=0.0)
    κ = compute_kappa(β₁, β₂, ρ, κ_prime)
    return SpringSliderParams(β₁, β₂, ρ, κ, v₀, σ)
end

# ---------------------------------------------------------------------------
# ODE right-hand side
# ---------------------------------------------------------------------------

"""
    ode!(du, u, p, t)

In-place RHS for the two-state-variable quasi-static spring-slider:

    ẋ₁ = -κ(eˣ¹ - v₀) + eˣ¹[x₁(β₁-1) + x₂ - x₃] + ρeˣ¹(β₂x₁ + x₃)
    ẋ₂ = -κ(eˣ¹ - v₀)
    ẋ₃ = -ρeˣ¹(β₂x₁ + x₃)
"""
function ode!(du, u, p::SpringSliderParams, t)
    x₁, x₂, x₃ = u[1], u[2], u[3]
    (; β₁, β₂, ρ, κ, v₀) = p
    ex = exp(x₁)
    spring = κ * (ex - v₀)
    du[1] = -spring + ex * (x₁ * (β₁ - 1) + x₂ - x₃) + ρ * ex * (β₂ * x₁ + x₃)
    du[2] = -spring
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

Analytical Jacobian of the ODE right-hand side.

J₁₁ = eˣ¹[-κ + (1+x₁)(β₁-1) + x₂ - x₃ + ρβ₂(1+x₁) + ρx₃]
J₁₂ = eˣ¹
J₁₃ = eˣ¹(ρ - 1)
J₂₁ = -κeˣ¹,  J₂₂ = 0,  J₂₃ = 0
J₃₁ = -ρeˣ¹(β₂(1+x₁) + x₃),  J₃₂ = 0,  J₃₃ = -ρeˣ¹
"""
function jacobian_f(u, p::SpringSliderParams)
    x₁, x₂, x₃ = u[1], u[2], u[3]
    (; β₁, β₂, ρ, κ) = p
    ex = exp(x₁)
    J11 = ex * (-κ + (1 + x₁) * (β₁ - 1) + x₂ - x₃ + ρ * β₂ * (1 + x₁) + ρ * x₃)
    J12 = ex
    J13 = ex * (ρ - 1)
    J21 = -κ * ex
    J31 = -ρ * ex * (β₂ * (1 + x₁) + x₃)
    J33 = -ρ * ex
    return @SMatrix [J11 J12 J13;
                     J21 0.0 0.0;
                     J31 0.0 J33]
end

"""
    trace_jac(u, p) -> Float64

Scalar trace of the Jacobian: tr(∂f/∂x) = J₁₁ - ρeˣ¹.
Used for Jacobian determinant tracking in the DA prediction step.
"""
function trace_jac(u, p::SpringSliderParams)
    x₁, x₂, x₃ = u[1], u[2], u[3]
    (; β₁, β₂, ρ, κ) = p
    ex = exp(x₁)
    J11 = ex * (-κ + (1 + x₁) * (β₁ - 1) + x₂ - x₃ + ρ * β₂ * (1 + x₁) + ρ * x₃)
    return J11 - ρ * ex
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
