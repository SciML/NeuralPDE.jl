using AdvancedHMC, LogDensityProblems, Lux, MCMCChains, ModelingToolkit, NeuralPDE,
    Random, Test
using DomainSets: Interval

# This fixture runs first in PDEBPINN so it measures the sampler's first call.
@testset "Cold masked Bayesian PDE solve" begin
    @parameters t
    @variables u(..)
    derivative = Differential(t)(u(t))
    @named sys = PDESystem(
        derivative ~ 1, [u(0.0) ~ 0.0], [t ∈ Interval(0.0, 1.0)], [t], [u(t)]
    )
    data = [0.25 0.25; 0.75 0.75]
    disc = BayesianPINN(
        Lux.Chain(Lux.Dense(1, 1)), GridTraining(0.5);
        dataset = ([data], nothing), rng = Xoshiro(1)
    )
    mask = Dict(derivative => Symbolics.variable(:diff_u))
    Random.seed!(1)
    elapsed = @elapsed sol = ahmc_bayesian_pinn_pde(
        sys, disc; Dict_differentials = mask, draw_samples = 12, pretrain_iters = 0,
        saveats = [0.5]
    )
    @info "Cold masked Bayesian PDE solve" elapsed
    @test length(sol.original.samples) == 12
    @test elapsed < 600
end
