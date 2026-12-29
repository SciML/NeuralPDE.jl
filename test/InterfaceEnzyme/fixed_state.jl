include(joinpath(@__DIR__, "..", "helpers", "pinn_setup.jl"))
using ADTypes: AutoEnzyme
using Boltz.Layers: PeriodicEmbedding
using ComponentArrays: ComponentArray
using ForwardDiff: ForwardDiff
using ModelingToolkitBase: getdefault
using SymbolicIndexingInterface: getp

function periodic_default_gradient(prob)
    gradient = Ref{Vector{eltype(prob.u0)}}()
    solve(
        prob, Adam(0.001); maxiters = 1, callback = function (state, loss)
            gradient[] = copy(state.grad)
            return false
        end
    )
    return gradient[]
end

@testset "periodic Lux state" begin
    @parameters s
    @variables v(..)
    Ds = Differential(s)
    @named system = PDESystem(
        [Ds(v(s)) ~ cos(s)], [v(0.0) ~ 0.0], [s ∈ Interval(0.0, 2π)], [s], [v(s)]
    )
    chain = Chain(PeriodicEmbedding([1], [2π]), Dense(2, 1))
    ps, st = Lux.setup(Xoshiro(77), chain)
    ps = ComponentArray{Float64}(ps)
    a, b, c = 0.8, 0.3, -0.2
    ps.layer_2.weight .= [a b]
    ps.layer_2.bias .= c
    X = [0.1 0.7 2.0 4.7]
    expected = a .* sin.(X) .+ b .* cos.(X) .+ c
    @test first(Lux.apply(chain, X, ps, st)) ≈ expected

    @testset "$derivative" for derivative in (FiniteDifferenceDerivative(), EnzymeForwardDerivative())
        prob = discretize(
            system,
            PhysicsInformedNN(chain, GridTraining(0.25); init_params = ps, rng = Xoshiro(77), derivative)
        )
        @test prob.f.adtype isa AutoEnzyme
        md = pinn_metadata(prob)
        phi = NeuralPDE.trial_function(only(md.networks), prob.u0)
        @test phi(X) ≈ expected
        @test map(phi, vec(X)) ≈ vec(expected)
        @test phi(X .+ 2π) ≈ expected

        xs = vec(getp(prob, md.blocks[1].xs)(prob))
        residual = (a - 1) .* cos.(xs) .- b .* sin.(xs)
        loss = sum(abs2, residual) / length(xs) + (b + c)^2
        gradient = [
            2sum(residual .* cos.(xs)) / length(xs),
            -2sum(residual .* sin.(xs)) / length(xs) + 2(b + c), 2(b + c),
        ]
        @test prob.f(prob.u0, prob.p) ≈ loss
        @test ForwardDiff.gradient(w -> prob.f(w, prob.p), prob.u0) ≈ gradient
        @test periodic_default_gradient(prob) ≈ gradient
        @test phi(X) ≈ expected
    end
end

@testset "periodic Lux state Float32 gradient" begin
    @parameters s
    @variables v(..)
    @named system = PDESystem(
        [v(s) ~ s], [], [s ∈ Interval(0.0f0, 1.0f0)], [s], [v(s)]
    )
    chain = Chain(PeriodicEmbedding([1], [2π]), Dense(2, 1))
    ps = ComponentArray{Float32}(Lux.initialparameters(Xoshiro(77), chain))
    a, b, c = 0.8f0, 0.3f0, -0.2f0
    ps.layer_2.weight .= [a b]
    ps.layer_2.bias .= c
    prob = discretize(
        system, PhysicsInformedNN(chain, GridTraining(0.25f0); init_params = ps, rng = Xoshiro(77))
    )

    @test prob.f.adtype isa AutoEnzyme
    xs = vec(getp(prob, only(pinn_metadata(prob).blocks).xs)(prob))
    sin_xs, cos_xs = sin.(xs), cos.(xs)
    residual = a .* sin_xs .+ b .* cos_xs .+ c .- xs
    gradient = (2.0f0 / length(xs)) .* [sum(residual .* sin_xs), sum(residual .* cos_xs), sum(residual)]
    @test periodic_default_gradient(prob) ≈ gradient

    other_chain = Chain(PeriodicEmbedding([1], [Float64(π)]), Dense(2, 1))
    other_prob = discretize(
        system,
        PhysicsInformedNN(other_chain, GridTraining(0.25f0); init_params = ps, rng = Xoshiro(77))
    )
    net = only(pinn_metadata(prob).networks)
    other_net = only(pinn_metadata(other_prob).networks)
    @test typeof(getdefault(net.NN)) === typeof(getdefault(other_net.NN))
    X = Float32[0.125 0.25]
    @test NeuralPDE.trial_function(net, prob.u0)(X) ≈ a .* sin.(X) .+ b .* cos.(X) .+ c
    @test NeuralPDE.trial_function(other_net, other_prob.u0)(X) ≈
        a .* sin.(2 .* X) .+ b .* cos.(2 .* X) .+ c
end
