using AdvancedHMC, Distributions, LogDensityProblems, Lux, MCMCChains,
    ModelingToolkit, NeuralPDE, Random, SciMLBase, Test
using DomainSets: Interval
using LinearAlgebra: I
using MonteCarloMeasurements: nparticles

@testset "Bayesian PDE sampler argument validation" begin
    @parameters t
    @variables u(..)
    Dt = Differential(t)
    @named sys = PDESystem(
        Dt(u(t)) ~ 1.0, [u(0.0) ~ 0.0], [t ∈ Interval(0.0, 1.0)], [t], [u(t)]
    )
    data = [0.25 0.25; 0.75 0.75]
    chain = Lux.Chain(Lux.Dense(1, 1))
    disc = BayesianPINN(
        chain, GridTraining(0.5); dataset = ([data], nothing), rng = Xoshiro(1)
    )
    D = Dict(Dt(u(t)) => Symbolics.variable(:diff_u))
    function fit(; draw_samples = 12, kwargs...)
        Random.seed!(1)
        return ahmc_bayesian_pinn_pde(
            sys, disc; pretrain_iters = 0, draw_samples, saveats = [0.5],
            Dict_differentials = D, kwargs...
        )
    end

    invalid = Any[
        (name, (; name => [σ]))
            for name in (:phystd, :bcstd, :l2std, :phynewstd)
            for σ in (-0.3, 0.0, NaN, Inf)
    ]
    for priorsNNw in ((0.0, -1.0), (0.0, 0.0), (0.0, NaN), (0.0, Inf), (NaN, 1.0), (Inf, 1.0))
        push!(invalid, (:priorsNNw, (; priorsNNw)))
    end
    for draw_samples in (0, -1)
        push!(invalid, (:draw_samples, (; draw_samples)))
    end
    for numensemble in (-1, 0, 13)
        push!(invalid, (:numensemble, (; numensemble)))
    end
    for (name, kwargs) in invalid
        @test_throws ArgumentError fit(; kwargs...)
        @test_throws "`$name`" fit(; kwargs...)
    end

    # The default ensemble is a third of the draws, and at least one.
    for (draw_samples, kept) in ((1, 1), (2, 1), (12, 4))
        sol = fit(; draw_samples)
        @test length(sol.original.samples) == draw_samples
        @test nparticles(first(first(sol.estimated_nn_params))) == kept
        @test nparticles(first(only(sol.ensemblesol))) == kept
    end
    sol = fit(; draw_samples = 2, numensemble = 2)
    @test nparticles(first(first(sol.estimated_nn_params))) == 2

    # Direct users of the likelihood terms get `-Inf`, as for the residual terms.
    prob = SciMLBase.discretize(
        sys, PhysicsInformedNN(chain, GridTraining(0.5); rng = Xoshiro(1))
    )
    md = NeuralPDE.pinn_metadata(prob)
    ext = Base.get_extension(NeuralPDE, :NeuralPDEBPINNExt)
    fns = [(X, θ) -> reshape(θ[1] .* X[1, :] .+ θ[2], 1, :)]
    quad = ext.build_data_quadrature(sys, D, [data], fns, [2], md)
    θ = [0.5, 0.25]
    for σ in (-0.3, 0.0, NaN, Inf)
        target = ext.PDELogTargetDensity(
            2, prob, (), Float64[], [MvNormal(zeros(2), I)], 0,
            [data], [σ], fns, [2], Float64[], nothing, nothing
        )
        @test ext.L2LossData(target, θ) == -Inf
        @test quad(θ, [σ]) == -Inf
    end
end
