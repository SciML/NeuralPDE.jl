using AdvancedHMC, Distributions, LogDensityProblems, Lux, MCMCChains,
    ModelingToolkit, NeuralPDE, Random, SciMLBase, Test
using DomainSets: Interval

@testset "Bayesian PDE posterior uses collocation and observed values" begin
    @parameters t
    @variables u(..)
    @named sys = PDESystem(
        [Differential(t)(u(t)) ~ 1, 1 ~ 1], [u(0.0) ~ 0.0],
        [t ∈ Interval(0.0, 1.0)], [t], [u(t)]
    )
    data_pde = [0.4 0.25; 0.8 0.75]
    data_bc = [0.2 0.0]
    disc = BayesianPINN(
        Lux.Chain(Lux.Dense(1, 1)), GridTraining(0.5);
        dataset = ([data_pde], [data_bc]), rng = Xoshiro(1)
    )
    Random.seed!(1)
    sol = ahmc_bayesian_pinn_pde(
        sys, disc; draw_samples = 12, pretrain_iters = 0, saveats = [0.5],
        phystd = [0.3, 0.4], bcstd = [0.5], l2std = [0.7]
    )

    function posterior((a, b))
        prior = logpdf(Normal(0, 2), a) + logpdf(Normal(0, 2), b)
        physics = 2 * logpdf(Normal(0, 0.3), a - 1) +
            logpdf(Normal(0, 0.4), 0) + logpdf(Normal(0, 0.5), b)
        values = sum(logpdf(Normal(a * x + b, 0.7), y) for (y, x) in eachrow([data_pde; data_bc]))
        return prior + physics + values
    end
    @test length(sol.original.samples) == 12
    @test [stat.log_density for stat in sol.original.statistics] ≈
        posterior.(sol.original.samples) rtol = 1.0e-8
end

@testset "Per-variable observations with an empty matrix" begin
    @parameters x
    @variables u(..) v(..)
    Dx = Differential(x)
    @named sys = PDESystem(
        [Dx(u(x)) ~ v(x), Dx(v(x)) ~ 1.0], [u(0.0) ~ 1.0, v(0.0) ~ 0.0],
        [x ∈ Interval(0.0, 1.0)], [x], [u(x), v(x)]
    )
    chains = [Lux.Chain(Lux.Dense(1, 1)), Lux.Chain(Lux.Dense(1, 1))]
    du = [1.5 0.25; -0.5 0.75]
    dv = [0.3 0.4]
    disc = BayesianPINN(
        chains, GridTraining(0.5); dataset = ([du, dv], [du, zeros(0, 2)]),
        rng = Xoshiro(2)
    )
    Random.seed!(1)
    sol = ahmc_bayesian_pinn_pde(
        sys, disc; draw_samples = 12, pretrain_iters = 0, saveats = [0.5],
        phystd = [0.3, 0.4], bcstd = [0.5, 0.6], l2std = [0.7, 0.8]
    )
    function posterior((a, b, c, d))
        prior = sum(logpdf.(Normal(0, 2), (a, b, c, d)))
        physics = sum(logpdf(Normal(0, 0.3), a - (c * x + d)) for x in (0.5, 1.0)) +
            2 * logpdf(Normal(0, 0.4), c - 1) + logpdf(Normal(0, 0.5), b - 1) +
            logpdf(Normal(0, 0.6), d)
        values = 2 * sum(logpdf(Normal(a * x + b, 0.7), y) for (y, x) in eachrow(du)) +
            logpdf(Normal(c * dv[1, 2] + d, 0.8), dv[1, 1])
        return prior + physics + values
    end
    @test [stat.log_density for stat in sol.original.statistics] ≈
        posterior.(sol.original.samples) rtol = 1.0e-8

    for dataset in (([du], nothing), ([du, dv], [du, nothing]))
        invalid = BayesianPINN(chains, GridTraining(0.5); dataset, rng = Xoshiro(2))
        @test_throws ArgumentError ahmc_bayesian_pinn_pde(sys, invalid)
    end
end

@testset "Observation coordinates must match network argument order" begin
    @parameters x t
    @variables u(..)
    @named sys = PDESystem(
        Differential(t)(u(t, x)) ~ 1.0, [u(0.0, x) ~ 0.0],
        [x ∈ Interval(0.0, 1.0), t ∈ Interval(0.0, 1.0)], [x, t], [u(t, x)]
    )
    disc = BayesianPINN(
        Lux.Chain(Lux.Dense(2, 1)), GridTraining(0.5);
        dataset = ([[0.4 0.2 0.3]], nothing), rng = Xoshiro(3)
    )
    @test_throws "system independent variables in order" ahmc_bayesian_pinn_pde(sys, disc)
end

@testset "symbolic_discretize forwards keywords" begin
    @parameters t x[1:2]
    @variables u(..) w(..)
    xs = collect(x)
    @named scalar_sys = PDESystem(
        Differential(t)(w(t)) ~ 1.0, [w(0.0) ~ 0.0], [t ∈ Interval(0.0, 1.0)], [t], [w(t)]
    )
    @named array_sys = PDESystem(
        Differential(xs[1])(u(x)) ~ 1.0, [u([0.0, xs[2]]) ~ 0.0],
        [xs[1] ∈ Interval(0.0, 1.0), xs[2] ∈ Interval(0.0, 1.0)], [x], [u(x)]
    )
    for (sys, ninputs) in ((scalar_sys, 1), (array_sys, 2))
        disc = BayesianPINN(Lux.Chain(Lux.Dense(ninputs, 1)), GridTraining(0.5); rng = Xoshiro(3))
        @test SciMLBase.symbolic_discretize(sys, disc; checks = false) isa
            ModelingToolkit.System
        @test SciMLBase.symbolic_discretize(sys, disc) isa ModelingToolkit.System
    end
end

@testset "Array-argument system with observations" begin
    @parameters x[1:2]
    @variables u(..)
    xs = collect(x)
    D1, D2 = Differential(xs[1]), Differential(xs[2])
    @named sys = PDESystem(
        D1(u(x)) + D2(u(x)) + u(x) ~ xs[1] * xs[2], [u([0.0, xs[2]]) ~ 0.0],
        [xs[1] ∈ Interval(0.0, 1.0), xs[2] ∈ Interval(0.0, 1.0)], [x], [u(x)]
    )
    chain = Lux.Chain(Lux.Dense(2, 1))
    data = [0.4 0.2 0.3; -0.1 0.8 0.6]
    data_bc = [0.2 0.0 0.25]
    phystd, bcstd, l2std = [0.3], [0.5], [0.7]

    field((a, b, c), x1, x2) = a * x1 + b * x2 + c
    pde_residual(θ, x1, x2) = θ[1] + θ[2] + field(θ, x1, x2) - x1 * x2
    # Collocation: x1 ∈ {0.5, 1}, x2 ∈ {0, 0.5, 1}, and x2 ∈ {0, 0.5, 1} on x1 = 0.
    collocation(θ) =
        sum(
        logpdf(Normal(0, 0.3), pde_residual(θ, x1, x2))
            for x1 in (0.5, 1.0), x2 in (0.0, 0.5, 1.0)
    ) +
        sum(logpdf(Normal(0, 0.5), field(θ, 0.0, x2)) for x2 in (0.0, 0.5, 1.0))
    observations(θ) = sum(
        logpdf(Normal(field(θ, x1, x2), 0.7), y) for (y, x1, x2) in eachrow([data; data_bc])
    )
    posterior(θ) = sum(logpdf.(Normal(0, 2), θ)) + collocation(θ) + observations(θ)

    disc = BayesianPINN(
        chain, GridTraining(0.5); dataset = ([data], [data_bc]), rng = Xoshiro(4)
    )
    Random.seed!(1)
    sol = ahmc_bayesian_pinn_pde(
        sys, disc; draw_samples = 12, pretrain_iters = 0, saveats = [0.5, 0.5],
        phystd, bcstd, l2std
    )
    @test length(sol.original.samples) == 12
    @test [stat.log_density for stat in sol.original.statistics] ≈
        posterior.(sol.original.samples) rtol = 1.0e-8

    # One column per scalar component is required.
    short = BayesianPINN(
        chain, GridTraining(0.5); dataset = ([data[:, 1:2]], nothing), rng = Xoshiro(4)
    )
    @test_throws ArgumentError ahmc_bayesian_pinn_pde(sys, short; saveats = [0.5, 0.5])
end
