const V3 = SVector{3,Float64}

"""
    Slider(; κ′, ν=0.005, σ=(0, 0, 0), β₁=1.0, β₂=0.84, ρ=0.048)

The model. The state is x₁ (log slip velocity), x₂ (dimensionless shear stress) and x₃
(friction state):

    ẋ₁ = [-κ(eˣ¹ - 1) + eˣ¹(x₁(β₁-1) + x₂ - x₃) + ρeˣ¹(β₂x₁ + x₃)] / (1 + νeˣ¹)
    ẋ₂ = -κ(eˣ¹ - 1) - νeˣ¹ẋ₁
    ẋ₃ = -ρeˣ¹(β₂x₁ + x₃)

`κ′` is the stiffness relative to its critical value, `ν` the radiation damping and `σ` the
amplitude of independent additive Wiener noise on each variable.

The default ν is in the range used by Gualandi et al. (2023): 20 times the standard value,
0.0067 to 0.0039 for normal stresses of 13.6 to 23 MPa. Their model has a fourth variable,
the pore pressure, and other friction parameters, so this is not their model.
"""
struct Slider
    β₁::Float64
    β₂::Float64
    ρ::Float64
    κ::Float64
    ν::Float64
    σ::V3
end

function Slider(; κ′, ν=0.005, σ=(0.0, 0.0, 0.0), β₁=1.0, β₂=0.84, ρ=0.048)
    κ1 = β₁ - 1
    κ_critical = (κ1 + ρ * (2β₁ + (β₂ - 1) * (2 + ρ)) +
                  sqrt(4ρ^2 * (κ1 + β₂) + (κ1 + ρ^2 * (β₂ - 1))^2)) / (2 * (1 + ρ))
    return Slider(β₁, β₂, ρ, κ′ * κ_critical, ν, V3(σ))
end

"The same model with noise amplitude `σ`."
with_noise(m::Slider, σ) = Slider(m.β₁, m.β₂, m.ρ, m.κ, m.ν, V3(σ))

@inline function drift(x::V3, m::Slider)
    ex = exp(x[1])
    spring = m.κ * (ex - 1)
    healing = m.ρ * ex * (m.β₂ * x[1] + x[3])
    dx1 = (-spring + ex * (x[1] * (m.β₁ - 1) + x[2] - x[3]) + healing) / (1 + m.ν * ex)
    return V3(dx1, -spring - m.ν * ex * dx1, -healing)
end

"Analytical Jacobian of `drift`."
@inline function jacobian(x::V3, m::Slider)
    ex = exp(x[1])
    D = 1 + m.ν * ex
    dx1 = drift(x, m)[1]
    J11 = (ex * (-m.κ + (1 + x[1]) * (m.β₁ - 1) + x[2] - x[3] + m.ρ * (m.β₂ * (1 + x[1]) + x[3])) -
           m.ν * ex * dx1) / D
    J12 = ex / D
    J13 = ex * (m.ρ - 1) / D
    return SMatrix{3,3}(J11, -m.κ * ex - m.ν * ex * (dx1 + J11), -m.ρ * ex * (m.β₂ * (1 + x[1]) + x[3]),
        J12, -m.ν * ex * J12, 0.0,
        J13, -m.ν * ex * J13, -m.ρ * ex)
end
