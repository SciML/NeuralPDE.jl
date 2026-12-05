using AdvancedHMC, Distributions, LogDensityProblems, Lux, MCMCChains,
    ModelingToolkit, NeuralPDE, Random, Test
using DomainSets: Interval

@testset "Bayesian PDE kernel selection" begin
    ext = Base.get_extension(NeuralPDE, :NeuralPDEBPINNExt)

    leapfrog = AdvancedHMC.Leapfrog(0.05)
    kern_hmc = ext.ahmc_kernel(AdvancedHMC.HMC(0.1, 7), leapfrog)
    @test kern_hmc.τ.integrator === leapfrog
    @test kern_hmc.τ.termination_criterion isa AdvancedHMC.FixedNSteps
    @test kern_hmc.τ.termination_criterion.L == 7

    jittered = AdvancedHMC.JitteredLeapfrog(0.05, 0.1)
    kern_nuts = ext.ahmc_kernel(
        AdvancedHMC.NUTS(0.65; max_depth = 4, Δ_max = 123.0), jittered
    )
    @test kern_nuts.τ.integrator === jittered
    @test kern_nuts.τ.termination_criterion isa AdvancedHMC.GeneralisedNoUTurn
    @test kern_nuts.τ.termination_criterion.max_depth == 4
    @test kern_nuts.τ.termination_criterion.Δ_max == 123.0

    @parameters x
    @variables u(..)
    @named sys = PDESystem(
        Differential(x)(u(x)) ~ cos(x), [u(0.0) ~ 0.0],
        [x ∈ Interval(0.0, 1.0)], [x], [u(x)]
    )
    disc = BayesianPINN(
        Lux.Chain(Lux.Dense(1, 2, tanh), Lux.Dense(2, 1)), GridTraining(0.5);
        rng = Xoshiro(1)
    )
    function fit(; kwargs...)
        Random.seed!(1)
        return ahmc_bayesian_pinn_pde(
            sys, disc; pretrain_iters = 0, draw_samples = 12,
            numensemble = 4, saveats = [0.5], phystd = [0.3], bcstd = [0.3],
            kwargs...
        )
    end
    sol_hmc = fit()
    @test length(sol_hmc.original.samples) == 12
    sol_nuts = fit(
        Kernel = AdvancedHMC.NUTS(0.65; max_depth = 4),
        Integratorkwargs = (
            Integrator = AdvancedHMC.JitteredLeapfrog, jitter_rate = 0.05,
        )
    )
    @test length(sol_nuts.original.samples) == 12
end
