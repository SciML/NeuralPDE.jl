using AdvancedHMC, Lux, MCMCChains, ModelingToolkit, NeuralPDE, Random, Test
using DomainSets: Interval

@testset "Bayesian PDE sampler rejects exact boundary constraints" begin
    @parameters t
    @variables u(..)
    Dt = Differential(t)
    @named sys = PDESystem(
        Dt(u(t)) ~ 1.0, [u(0.0) ~ 0.0], [t ∈ Interval(0.0, 1.0)], [t], [u(t)]
    )
    disc = BayesianPINN(
        Lux.Chain(Lux.Dense(1, 1)), GridTraining(0.5);
        boundary_policy = :constraints, rng = Xoshiro(1)
    )
    for pretrain_iters in (0, 1)
        @test_throws ArgumentError(
            "Bayesian PDE sampling requires `boundary_policy = :penalty` for Gaussian boundary likelihoods."
        ) ahmc_bayesian_pinn_pde(
            sys, disc; pretrain_iters, draw_samples = 12, saveats = [0.5]
        )
    end
end
