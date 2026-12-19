using NeuralPDE, Lux, ComponentArrays, ForwardDiff, LinearAlgebra, StableRNGs, Statistics

const NR_DX = 0.01
const NR_TSPAN = (0.0, 1.0)
const NR_GRID = collect(NR_TSPAN[1]:NR_DX:NR_TSPAN[2])
# Disjoint from the training grid: accuracy is judged between collocation points.
const NR_EVAL = collect(0.005:0.01:0.995)
const NR_ω = 2π

nr_chain(m) = Chain(Dense(1 => 16, tanh), Dense(16 => 16, tanh), Dense(16 => m))

# S: u' = p₁ cos(ωt) − p₂ u, u(0) = 0.5.
const NR_pS = [2.0, 0.5]
const NR_u0S = 0.5
nr_fS(u, p, t) = p[1] * cos(NR_ω * t) - p[2] * u
function nr_uS(t; p = NR_pS, u0 = NR_u0S)
    b, a = p
    c = b / (a^2 + NR_ω^2)
    return (u0 - c * a) * exp(-a * t) + c * (a * cos(NR_ω * t) + NR_ω * sin(NR_ω * t))
end

# V: u' = [p cos(ωt) − u₁, −u₂], u(0) = [0.5, 1.0]; pointwise and batched forms of the same RHS.
const NR_pV = 1.5
const NR_u0V = [0.5, 1.0]
nr_fV(u, p, t) = [p * cos(NR_ω * t) - u[1], -u[2]]
nr_fVb(u, p, t) = vcat(p .* cos.(NR_ω .* t') .- u[1:1, :], -u[2:2, :])
function nr_uV(t; p = NR_pV, u0 = NR_u0V)
    c = p / (1 + NR_ω^2)
    return [(u0[1] - c) * exp(-t) + c * (cos(NR_ω * t) + NR_ω * sin(NR_ω * t)), u0[2] * exp(-t)]
end

# C: the complex Bloch system of test/NNODE/nnode__ode_complex_numbers.jl.
const NR_pC = [2.0, 0.0, 1.0]
const NR_TSPAN_C = (0.0, 2.0)
function nr_fC(u, p, t)
    Ω, Δ, Γ = p
    γ = Γ / 2
    ρ₁₁, ρ₂₂, ρ₁₂, ρ₂₁ = u
    return [
        im * Ω * (ρ₁₂ - ρ₂₁) + Γ * ρ₂₂;
        -im * Ω * (ρ₁₂ - ρ₂₁) - Γ * ρ₂₂;
        -(γ + im * Δ) * ρ₁₂ - im * Ω * (ρ₂₂ - ρ₁₁);
        conj(-(γ + im * Δ) * ρ₁₂ - im * Ω * (ρ₂₂ - ρ₁₁))
    ]
end
nr_u0C() = ComplexF64[1, 0, 0, 0]
nr_chainC() = Chain(
    Dense(1 => 16, tanh; init_weight = glorot_normal(ComplexF64)),
    Dense(16 => 4; init_weight = kaiming_normal(ComplexF64))
)

nr_params(chain, ::Type{T}; seed = 1) where {T} =
    ComponentArray{T}(first(Lux.setup(StableRNG(seed), chain)))
nr_params(chain; seed = 1) = ComponentArray(first(Lux.setup(StableRNG(seed), chain)))
nr_st(chain) = last(Lux.setup(StableRNG(1), chain))

# phi and θ as NNODE's __solve builds them when init_params is given.
function nr_phi_theta(chain, t0, u0, ps)
    phi, _ = NeuralPDE.generate_phi_θ(chain, t0, u0, ps)
    return phi, ComponentArray(; depvar = ps)
end

# Independent reference trial function u(t) = u0 + (t − t0)·NN(t), batch-of-one evaluation.
function nr_u_ref(chain, st, t0, u0, ps, t)
    nn = first(chain(reshape([t], 1, 1), ps, st))
    return u0 isa Number ? u0 + (t - t0) * only(nn) : u0 .+ (t - t0) .* vec(nn)
end

nr_dudt_ref(chain, st, t0, u0, ps, ts) = reduce(
    hcat, [vec(collect(ForwardDiff.derivative(s -> nr_u_ref(chain, st, t0, u0, ps, s), t))) for t in ts]
)

# Exact-derivative residual loss (1/N) Σᵢ ‖u'(tᵢ) − f(u(tᵢ), p, tᵢ)‖².
function nr_loss_exact(chain, st, t0, u0, f, p, ps, ts)
    r = sum(ts) do t
        u = nr_u_ref(chain, st, t0, u0, ps, t)
        du = ForwardDiff.derivative(s -> nr_u_ref(chain, st, t0, u0, ps, s), t)
        sum(abs2, vec(collect(du)) .- vec(collect(f(u, p, t))))
    end
    return r / length(ts)
end

# Forward-difference residual loss with NNODE's step rule ε = √max(eps(T_t), eps(real T_θ)).
function nr_loss_fd(
        chain, st, t0, u0, f, p, ps, ts; ϵ = sqrt(max(eps(eltype(ts)), eps(real(eltype(ps)))))
    )
    r = sum(ts) do t
        u = nr_u_ref(chain, st, t0, u0, ps, t)
        du = (nr_u_ref(chain, st, t0, u0, ps, t + ϵ) .- u) ./ ϵ
        sum(abs2, vec(collect(du)) .- vec(collect(f(u, p, t))))
    end
    return r / length(ts)
end

nr_relerr(x, y) = maximum(abs, x .- y) / maximum(abs, y)
nr_relnorm(x, y) = norm(x .- y) / norm(y)
