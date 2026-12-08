using AdvancedHMC, LogDensityProblems, Lux, MCMCChains, ModelingToolkit,
    MonteCarloMeasurements, NeuralPDE, Random, SciMLBase, Test
using DomainSets: Interval

@testset "Bayesian PDE posterior reconstruction" begin
    ext = Base.get_extension(NeuralPDE, :NeuralPDEBPINNExt)
    @parameters t k
    @variables u(..)
    @named sys = PDESystem(
        Differential(t)(u(t)) ~ k, [u(0.0) ~ 0.0],
        [t ∈ Interval(0.0, 1.0)], [t], [u(t)], [k]
    )
    predict(X, θ) = θ[1] .+ θ[end] .* X
    numensemble = 64
    allocated = map((32, 128)) do width
        chain = Lux.Chain(Lux.Dense(1, width), Lux.Dense(width, 1))
        disc = PhysicsInformedNN(chain, GridTraining(0.5); param_estim = true, rng = Xoshiro(5))
        md = NeuralPDE.pinn_metadata(SciMLBase.symbolic_discretize(sys, disc))
        nweights = Lux.parameterlength(chain)
        target = (; extraparams = 1, net_lengths = [nweights], network_fns = (predict,))
        draws = [Float64.(1:(nweights + 1)) .+ 1000i for i in 1:(numensemble + 2)]
        retained = draws[(end - numensemble + 1):end]

        curves, weights, coefficients, grids = ext.inference(draws, md, [0.5], numensemble, target)
        @test Array(only(weights)) == reduce(hcat, retained)'[:, 1:nweights]
        @test Array(only(coefficients)) == last.(retained)
        @test Array(only(curves)) == reduce(vcat, [predict(only(grids), draw[1:nweights]) for draw in retained])
        return @allocated ext.inference(draws, md, [0.5], numensemble, target)
    end
    @test allocated[2] / allocated[1] ≤ 5
end
