using NeuralPDE, ModelingToolkit, SciMLBase, Lux, Random, Test
using AdvancedHMC, MCMCChains, LogDensityProblems
using Distributions: Normal, logpdf
using DomainSets: Interval

struct CountingWarmStartTraining <: NeuralPDE.AbstractTrainingStrategy
    draws::Threads.Atomic{Int}
end

function NeuralPDE.collocation_count(::CountingWarmStartTraining, kind, ivpos, bounds, pinned)
    return NeuralPDE.collocation_count(StochasticTraining(4), kind, ivpos, bounds, pinned)
end

function NeuralPDE.sample_points(strategy::CountingWarmStartTraining, block::NeuralPDE.ResidualBlock, rng)
    draw = Threads.atomic_add!(strategy.draws, 1)
    return reshape(collect(1:(block.npoints)) ./ (5 + draw), 1, :), nothing
end

NeuralPDE.resamples(::CountingWarmStartTraining) = true

@testset "Bayesian PDE warm starts share one fixed batch with $discretizer" for discretizer in (
        BayesianPINN, PhysicsInformedNN,
    )
    @parameters t
    @variables u(..)
    Dt = Differential(t)
    @named sys = PDESystem(
        Dt(u(t)) ~ t, [u(0.0) ~ 0.0],
        [t ∈ Interval(0.0, 1.0)], [t], [u(t)]
    )
    strategy = CountingWarmStartTraining(Threads.Atomic{Int}(0))
    disc = discretizer(Lux.Chain(Lux.Dense(1, 1)), strategy; rng = Xoshiro(100))
    noise = 0.3
    Random.seed!(100)
    solutions, output = mktemp() do _, io
        solutions = redirect_stdout(io) do
            ahmc_bayesian_pinn_pde(
                sys, disc; nchains = 2, draw_samples = 12, numensemble = 4,
                pretrain_iters = 3, verbose = true, saveats = [0.5], phystd = [noise], bcstd = [noise]
            )
        end
        flush(io)
        seekstart(io)
        return solutions, read(io, String)
    end
    @test count("Pretrain objective after 3 Adam steps:", output) == length(solutions) == 2
    @test all(sol -> length(sol.original.samples) == 12, solutions)
    @test strategy.draws[] == 1

    function posterior((slope, bias))
        prior = logpdf(Normal(0, 2), slope) + logpdf(Normal(0, 2), bias)
        physics = sum(logpdf(Normal(0, noise), slope - t) for t in (0.2, 0.4, 0.6, 0.8))
        return prior + physics + logpdf(Normal(0, noise), bias)
    end
    for sol in solutions
        @test [stat.log_density for stat in sol.original.statistics] ≈
            posterior.(sol.original.samples) rtol = 1.0e-8
    end
end

@testset "Warm start disabling resampling preserves the RNG streams for $discretizer" for discretizer in (
        BayesianPINN, PhysicsInformedNN,
    )
    @parameters t
    @variables u(..)
    Dt = Differential(t)
    @named sys = PDESystem(
        Dt(u(t)) ~ t, [u(0.0) ~ 0.0],
        [t ∈ Interval(0.0, 1.0)], [t], [u(t)]
    )
    function run_warm(resampling)
        Random.seed!(100)
        chain = Lux.Chain(Lux.Dense(1, 1))
        strategy = StochasticTraining(4)
        disc = if discretizer === BayesianPINN
            discretizer(chain, strategy; resampling)
        else
            discretizer(chain, strategy; rng = Xoshiro(100), resampling)
        end
        sol = ahmc_bayesian_pinn_pde(
            sys, disc; nchains = 1, draw_samples = 6, numensemble = 2,
            pretrain_iters = 2, verbose = false, saveats = [0.5], phystd = [0.3], bcstd = [0.3]
        )
        return (
            samples = sol.original.samples,
            log_density = [stat.log_density for stat in sol.original.statistics],
        )
    end
    @test run_warm(true) == run_warm(false)
end
