using NeuralPDE, Lux, ComponentArrays, StableRNGs, ForwardDiff, Test
using NeuralPDE: ODEPhi, generate_loss
using Integrals: IntegralProblem, QuadGKJL, solve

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

    @testset "chains that take one time at a time, batch = $batch" for batch in (true, false),
            layers in (
                (Dense(1, 4, tanh), WrappedFunction(x -> x[1:1])),
                (WrappedFunction(x -> [x[1]^2]), Dense(1, 4, tanh), Dense(4, 1)),
            )

        chain = Chain(layers...)
        ps, st = Lux.setup(StableRNG(0), chain)
        θ = ComponentArray(; depvar = Lux.f64(ps))
        phi = ODEPhi(chain, 0.0, 0.5, st)
        f(u, p, t) = -u
        loss = generate_loss(
            quadrature(), phi, f, false, (0.0, 1.0), 0.0, batch, false, false
        )
        @test loss(θ, nothing) ≈ reference_loss(phi, f, 0.0, θ) rtol = 1.0e-5
    end
end
