using NeuralPDE, Lux, ComponentArrays, StableRNGs, ForwardDiff, Test
using NeuralPDE: ODEPhi, generate_loss, is_columnwise, quadrature_residuals
using Integrals: Integrals, IntegralProblem, QuadGKJL
using OptimizationOptimisers: Adam
using Random: AbstractRNG
using SciMLBase: AbstractIntegralAlgorithm

# Records the widest batch it has seen.
struct WidestBatch <: Lux.AbstractLuxLayer end
Lux.initialstates(::AbstractRNG, ::WidestBatch) = (; widest = 0)
function (::WidestBatch)(x, ps, st)
    out = x isa AbstractVector ? ps.b : repeat(ps.b, 1, size(x, 2))
    return out, (; widest = max(st.widest, size(x, 2)))
end

# An identity activation whose `==` does not return a `Bool`.
struct TaggedIdentity{T} <: Function
    tag::T
end
(::TaggedIdentity)(x) = x
Base.:(==)(a::TaggedIdentity, ::Function) = a.tag
Base.:(==)(::Function, a::TaggedIdentity) = a.tag

# One-node rule that passes its node to the batched integrand.
struct MidpointBatch <: AbstractIntegralAlgorithm end
function Integrals.solve(prob::IntegralProblem, ::MidpointBatch; kwargs...)
    a, b = prob.domain
    return (; u = (b - a) * only(prob.f([(a + b) / 2], prob.p)))
end

quadrature() = QuadratureTraining(;
    quadrature_alg = QuadGKJL(), reltol = 1.0e-10, abstol = 1.0e-10, batch = 0
)

function phi_and_θ(u0, n_out, p = nothing)
    chain = Chain(Dense(1, 6, tanh), Dense(6, n_out))
    ps, st = Lux.setup(StableRNG(0), chain)
    ps = Lux.f64(ps)
    θ = p === nothing ? ComponentArray(; depvar = ps) : ComponentArray(; depvar = ps, p)
    return ODEPhi(chain, 0.0, u0, st), θ
end

# Differentiates the network one time at a time and integrates without batching.
function reference_loss(phi, f, p, θ)
    function integrand(t, θ)
        dudt = ForwardDiff.derivative(s -> phi(s, θ), t)
        return abs2(sum(abs2, dudt .- f(phi(t, θ), p === nothing ? θ.p : p, t)))
    end
    prob = IntegralProblem(integrand, (0.0, 1.0), θ)
    return solve(prob, QuadGKJL(); reltol = 1.0e-10, abstol = 1.0e-10).u
end

@testset "NNODE batched quadrature against per-point reference" begin
    scalar_f(u::Float64, p, t::Float64) = cos(2π * t) - u
    scalar_f(u::ForwardDiff.Dual, p, t::Float64) = cos(2π * t) - u
    system_f(u::AbstractVector, p, t::Float64) = [u[2], -u[1] + t]
    param_f(u, p, t) = p[1] * u + p[2] * t

    cases = (
        ("scalar", scalar_f, 0.5, 1, 2.0, false),
        ("system", system_f, [1.0, 0.0], 2, 2.0, false),
        ("parameters", param_f, 0.5, 1, [-1.0, 0.5], true),
    )
    @testset "$name, autodiff = $autodiff" for (name, f, u0, n_out, p, estim) in cases,
            autodiff in (false, true)

        phi, θ = phi_and_θ(u0, n_out, estim ? p : nothing)
        reference(θ) = reference_loss(phi, f, estim ? nothing : p, θ)
        value = reference(θ)
        gradient = ForwardDiff.gradient(reference, θ)
        # Forward differences in time are only accurate to about `sqrt(eps)`.
        rtol = autodiff ? 1.0e-8 : 1.0e-5

        for batch in (true, false)
            loss = generate_loss(
                quadrature(), phi, f, autodiff, (0.0, 1.0), p, batch, false, estim
            )
            @test loss(θ, nothing) ≈ value rtol = rtol
            @test ForwardDiff.gradient(θ -> loss(θ, nothing), θ) ≈ gradient rtol = rtol
        end
    end

    @testset "`u0` that is not a `Vector` keeps its type in `f`" begin
        u0 = ComponentArray(; x = 1.0, v = 0.0)
        f(u, p, t) = [u.v, -u.x]
        phi, θ = phi_and_θ(u0, 2)
        loss = generate_loss(
            quadrature(), phi, f, false, (0.0, 1.0), nothing, true, false, false
        )
        @test loss(θ, nothing) ≈ reference_loss(phi, f, 0.0, θ) rtol = 1.0e-5
    end

    # With `u0 = 0.5`, `f = -u` and a network that outputs the constant `b`, the residual
    # is `u0 + b * (1 + t)`.
    u0, b = 0.5, 0.7
    decay(u, p, t) = -u
    analytic_value = ((u0 + 2b)^5 - (u0 + b)^5) / (5b)
    analytic_db = 4 * (3u0^3 / 2 + 7u0^2 * b + 45u0 * b^2 / 4 + 31b^3 / 5)

    @testset "centering `WrappedFunction`, autodiff = $autodiff" for autodiff in (false, true)
        center(x) = x .- sum(x; dims = ndims(x)) ./ size(x, ndims(x))
        chain = Chain(WrappedFunction(center), Dense(1, 1))
        θ = ComponentArray(;
            depvar = (; layer_1 = NamedTuple(), layer_2 = (; weight = fill(0.3, 1, 1), bias = [b]))
        )
        phi = ODEPhi(chain, 0.0, u0, Lux.initialstates(StableRNG(0), chain))
        loss = generate_loss(
            quadrature(), phi, decay, autodiff, (0.0, 1.0), nothing, true, false, false
        )
        rtol = autodiff ? 1.0e-8 : 1.0e-5
        @test loss(θ, nothing) ≈ analytic_value rtol = rtol
        gradient = ForwardDiff.gradient(θ -> loss(θ, nothing), θ)
        @test gradient.depvar.layer_2.bias ≈ [analytic_db] rtol = rtol
        @test gradient.depvar.layer_2.weight ≈ zeros(1, 1) atol = 1.0e-8
    end

    @testset "stateful layer is only evaluated one time at a time" begin
        chain = WidestBatch()
        phi = ODEPhi(chain, 0.0, u0, Lux.initialstates(StableRNG(0), chain))
        θ = ComponentArray(; depvar = (; b = [b]))
        loss = generate_loss(
            quadrature(), phi, decay, false, (0.0, 1.0), nothing, true, false, false
        )
        @test phi.smodel.st.widest == 0
        @test loss(θ, nothing) ≈ analytic_value rtol = 1.0e-5
        @test loss(θ, nothing) ≈ analytic_value rtol = 1.0e-5
        @test phi.smodel.st.widest == 1
    end

    @testset "`solve` with a vector-only `WrappedFunction`" begin
        square(x::AbstractVector) = x .^ 2
        chain = Chain(WrappedFunction(square), Dense(1, 4, tanh), Dense(4, 1))
        ps = ComponentArray(Lux.f64(Lux.initialparameters(StableRNG(0), chain)))
        prob = ODEProblem(decay, u0, (0.0, 1.0))
        batched, pointwise = map((true, false)) do batch
            solve(prob, NNODE(chain, Adam(0.05), ps; batch); maxiters = 5)
        end
        @test batched.u ≈ pointwise.u
    end

    @testset "`solve` with an activation whose `==` returns `missing`" begin
        chain = Chain(Dense(1, 4, TaggedIdentity(missing)), Dense(4, 1))
        ps = ComponentArray(Lux.f64(Lux.initialparameters(StableRNG(0), chain)))
        prob = ODEProblem(decay, u0, (0.0, 1.0))
        default = solve(prob, NNODE(chain, Adam(0.05), ps); maxiters = 5)
        pointwise = solve(prob, NNODE(chain, Adam(0.05), ps; batch = false); maxiters = 5)
        @test default.u ≈ pointwise.u
    end

    @testset "one-node batch" begin
        chain = Chain(Dense(1, 1))
        phi = ODEPhi(chain, 0.0, u0, Lux.initialstates(StableRNG(0), chain))
        θ = ComponentArray(; depvar = (; layer_1 = (; weight = zeros(1, 1), bias = [b])))
        loss = generate_loss(
            QuadratureTraining(; quadrature_alg = MidpointBatch()), phi, decay, false,
            (0.0, 1.0), nothing, true, false, false
        )
        @test loss(θ, nothing) ≈ (u0 + 1.5b)^4 rtol = 1.0e-5
    end

    @testset "eligible chains are batched" begin
        @test is_columnwise(Chain(Dense(1, 4, σ), Chain(Dense(4, 4, relu)), Dense(4, 1)))
        @test !is_columnwise(Chain(Dense(1, 4, tanh), WrappedFunction(identity)))
        @test !is_columnwise(Dense(1, 4, x -> x^2))

        phi, θ = phi_and_θ(u0, 1)
        batched, pointwise = map((true, false)) do batch
            generate_loss(
                quadrature(), phi, decay, false, (0.0, 1.0), nothing, batch, false, false
            )
        end
        batched(θ, nothing)
        pointwise(θ, nothing)
        @test @allocations(batched(θ, nothing)) < @allocations(pointwise(θ, nothing)) / 3
    end

    @testset "`quadrature_residuals` is inferred, autodiff = $autodiff" for autodiff in
        (false, true)
        phi, θ = phi_and_θ(u0, 1)
        ts = [0.2, 0.8]
        residuals = @inferred quadrature_residuals(phi, decay, autodiff, ts, θ, nothing)
        @test residuals isa Vector{Float64}
    end
end
