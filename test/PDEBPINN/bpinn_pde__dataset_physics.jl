using NeuralPDE, ModelingToolkit, SciMLBase, Lux, Random, Distributions,
    AdvancedHMC, MCMCChains, LogDensityProblems, ForwardDiff, Test
using DomainSets: Interval
using LinearAlgebra: I
using SymbolicIndexingInterface: observed, symbolic_container
ext = Base.get_extension(NeuralPDE, :NeuralPDEBPINNExt)
@parameters x p
@variables u(..)
Dx = Differential(x)
@named sys = PDESystem(
    (Dx^2)(u(x)) + p * u(x) ~ x,
    [u(0.0) ~ 1.0, Dx(u(1.0)) ~ 2.0],
    [x ∈ Interval(0.0, 1.0)], [x], [u(x)], [p];
    initial_conditions = Dict(p => 1.0)
)
disc = PhysicsInformedNN(
    Lux.Chain(Lux.Dense(1, 2, tanh), Lux.Dense(2, 1)),
    GridTraining(0.25); param_estim = true, rng = Xoshiro(100)
)
md = NeuralPDE.pinn_metadata(SciMLBase.discretize(sys, disc))
xs = [0.2, 0.7]
data = hcat(zeros(2), xs)
network_fns = [(X, θ) -> reshape(θ[1] .* X[1, :] .^ 2, 1, :)]
ll = ext.build_physics_at_points(
    sys, [data], [data, data], network_fns, [1], md,
    [0.3], [0.4, 0.5]
)
function reference(θ)
    a, p = θ
    return sum(logpdf(Normal(0, 0.3), 2a + p * a * x^2 - x) for x in xs) +
        2logpdf(Normal(0, 0.4), -1.0) + 2logpdf(Normal(0, 0.5), 2a - 2)
end
θ = [0.7, 1.2]
@testset "Dataset-point physics analytic reference" begin
    @test ll(θ) ≈ reference(θ) rtol = 1.0e-8
    @test ForwardDiff.gradient(ll, θ) ≈ ForwardDiff.gradient(reference, θ) rtol = 1.0e-7
end

@testset "Scalar residual in Bayesian PDE target" begin
    @parameters x t k
    @variables u(..)
    pde = Differential(t)(u(x, t)) ~ k * x
    disc = PhysicsInformedNN(
        Lux.Chain(Lux.Dense(2, 1; use_bias = false)), GridTraining(0.5); rng = Xoshiro(102)
    )
    σ = 0.4
    function target(eqs, phystd)
        @named sys = PDESystem(
            eqs, [u(x, 0.0) ~ 0.0],
            [x ∈ Interval(0.0, 1.0), t ∈ Interval(0.0, 1.0)], [x, t], [u(x, t)],
            [k]; initial_conditions = Dict(k => 1.75)
        )
        prob = SciMLBase.discretize(sys, disc)
        md = NeuralPDE.pinn_metadata(prob)
        stds = ext._block_stds(md.blocks, phystd, [0.6])
        fns = [observed(symbolic_container(prob), block.residual) for block in md.blocks]
        return ext.PDELogTargetDensity(
            2, prob, fns, stds, [MvNormal(zeros(2), I)], 0,
            nothing, Float64[], (), [2], Float64[], nothing, nothing
        )
    end
    batch_target = target([pde], [0.3])
    scalar_target = target([pde, k ~ 1.75], [0.3, σ])
    batch_density(θ) = LogDensityProblems.logdensity(batch_target, θ)
    scalar_density(θ) = LogDensityProblems.logdensity(scalar_target, θ)
    θ = [0.5, 0.25]
    @test scalar_density(θ) - batch_density(θ) ≈ logpdf(Normal(0, σ), 0)
    @test ForwardDiff.gradient(scalar_density, θ) ≈ ForwardDiff.gradient(batch_density, θ)
    @test ForwardDiff.derivative(r -> ext.residual_logpdf(r, σ), 0.25) ≈ -0.25 / σ^2
end

@testset "Observational dataset validation" begin
    for invalid in ([data, data], [data[:, 1:1]])
        @test_throws ArgumentError ext.build_physics_at_points(
            sys, invalid, nothing, network_fns, [1], md, [0.3], [0.4, 0.5]
        )
    end
    D = Dict((Dx^2)(u(x)) => Symbolics.variable(:diff_1))
    quad = ext.build_data_quadrature(sys, D, [data], network_fns, [1], md)
    for stds in (Float64[], [0.3, 0.4])
        @test_throws ArgumentError quad(θ, stds)
    end
    for invalid in (Matrix{Float64}[], [data, data], [data[:, 1:1]])
        @test_throws ArgumentError ext.build_data_quadrature(
            sys, D, invalid, network_fns, [1], md
        )
    end
end

@testset "Data quadrature coordinate alignment" begin
    @parameters x t
    @variables u(..) v(..)
    Dt = Differential(t)
    for v_args in ([x, t], [t])
        @named coupled = PDESystem(
            [
                Dt(u(x, t)) ~ v(v_args...) + cos(x) + sin(t),
                Dt(v(v_args...)) ~ u(x, t) + sin(x) + cos(t),
            ],
            [u(x, 0.0) ~ 0.0, v(v_args[1:(end - 1)]..., 0.0) ~ 0.0],
            [x ∈ Interval(0.0, 1.0), t ∈ Interval(0.0, 1.0)],
            [x, t], [u(x, t), v(v_args...)]
        )
        disc = PhysicsInformedNN(
            [Lux.Chain(Lux.Dense(2, 1)), Lux.Chain(Lux.Dense(length(v_args), 1))],
            GridTraining(0.5); rng = Xoshiro(101)
        )
        md = NeuralPDE.pinn_metadata(SciMLBase.discretize(coupled, disc))
        data = [0.0 0.2 0.3; 0.0 0.4 0.5]
        shifted = copy(data)
        shifted[:, 3] .+= 0.1
        D = Dict(
            Dt(u(x, t)) => Symbolics.variable(:diff_u),
            Dt(v(v_args...)) => Symbolics.variable(:diff_v)
        )
        message = length(v_args) == 2 ? "matching coordinates" : "network's arguments"
        @test_throws message ext.build_data_quadrature(
            coupled, D, [data, shifted], [], [3, length(v_args) + 1], md
        )
        if length(v_args) == 2
            network_fns = [(X, θ) -> reshape(θ[1] .* X[2, :], 1, :) for _ in 1:2]
            quad = ext.build_data_quadrature(
                coupled, D, [data, data], network_fns, [3, 3], md
            )
            reference = sum(
                logpdf(Normal(0, 0.3), 0.5 - cos(row[2]) - sin(row[3])) +
                    logpdf(Normal(0, 0.4), 0.5 - sin(row[2]) - cos(row[3]))
                    for row in eachrow(data)
            )
            @test quad(fill(0.5, 6), [0.3, 0.4]) ≈ reference rtol = 1.0e-8
        end
    end
end

# The documented mapping is one matrix per dependent variable, even when the
# boundary-condition count differs from the variable count.
@testset "Per-variable datasets with mismatched BC count" begin
    @parameters x
    @variables u(..) v(..)
    Dx = Differential(x)
    eqs = [Dx(u(x)) ~ v(x), Dx(v(x)) ~ -u(x)]
    bcs = [u(0.0) ~ 1.0, v(0.0) ~ 0.0, Dx(u(1.0)) ~ 0.5]
    @named sys2 = PDESystem(eqs, bcs, [x ∈ Interval(0.0, 1.0)], [x], [u(x), v(x)])
    disc2 = PhysicsInformedNN(
        [Lux.Chain(Lux.Dense(1, 1)), Lux.Chain(Lux.Dense(1, 1))],
        GridTraining(0.25); rng = Xoshiro(1)
    )
    md2 = NeuralPDE.pinn_metadata(SciMLBase.discretize(sys2, disc2))
    # Trial fields u = a*x^2 and v = b*x.
    fns2 = [
        (X, θ) -> reshape(θ[1] .* vec(X[1, :]) .^ 2, 1, :),
        (X, θ) -> reshape(θ[1] .* vec(X[1, :]), 1, :),
    ]
    xs = [0.25, 0.75]
    du = hcat(zeros(2), xs)
    dv = hcat(ones(2), xs)
    ll = ext.build_physics_at_points(
        sys2, [du, dv], [du, dv], fns2, [1, 1], md2, [0.3, 0.4], [0.5, 0.6, 0.7]
    )
    function phys_reference(θ)
        a, b = θ
        return sum(logpdf(Normal(0, 0.3), 2a * x - b * x) for x in xs) +
            sum(logpdf(Normal(0, 0.4), b + a * x^2) for x in xs) +
            2 * logpdf(Normal(0, 0.5), -1.0) + 2 * logpdf(Normal(0, 0.6), 0.0) +
            2 * logpdf(Normal(0, 0.7), 2a - 0.5)
    end
    θ = [0.7, 1.2]
    @test ll(θ) ≈ phys_reference(θ) rtol = 1.0e-10
    @test ForwardDiff.gradient(ll, θ) ≈ ForwardDiff.gradient(phys_reference, θ) rtol = 1.0e-8

    # Value observations stay per-variable: changing only the second matrix
    # changes only the second variable's L2 term.
    prob2 = SciMLBase.discretize(sys2, disc2)
    function l2_value(dataset)
        target = ext.PDELogTargetDensity(
            2, prob2, [], Float64[], [MvNormal(zeros(2), I)], 0,
            dataset, [0.3, 0.4], fns2, [1, 1], Float64[], nothing, nothing
        )
        return ext.L2LossData(target, θ)
    end
    function l2_reference(du_vals, dv_vals)
        a, b = θ
        return sum(logpdf(Normal(a * x^2, 0.3), y) for (y, x) in zip(du_vals, xs)) +
            sum(logpdf(Normal(b * x, 0.4), y) for (y, x) in zip(dv_vals, xs))
    end
    dv_changed = hcat([2.0, -1.0], xs)
    @test l2_value([du, dv]) ≈ l2_reference(du[:, 1], dv[:, 1]) rtol = 1.0e-10
    @test l2_value([du, dv_changed]) - l2_value([du, dv]) ≈
        l2_reference(du[:, 1], dv_changed[:, 1]) - l2_reference(du[:, 1], dv[:, 1]) rtol = 1.0e-10

    # The public sampler accepts the same per-variable datasets.
    bayes_disc = BayesianPINN(
        [
            Lux.Chain(Lux.Dense(1, 2, tanh), Lux.Dense(2, 1)),
            Lux.Chain(Lux.Dense(1, 2, tanh), Lux.Dense(2, 1)),
        ],
        GridTraining(0.5); dataset = ([du, dv], [du, dv]), rng = Xoshiro(1)
    )
    Random.seed!(1)
    sol = ahmc_bayesian_pinn_pde(
        sys2, bayes_disc; pretrain_iters = 0, draw_samples = 12,
        numensemble = 4, saveats = [0.5], phystd = [0.3, 0.4],
        bcstd = [0.5, 0.6, 0.7], l2std = [0.3, 0.4]
    )
    @test length(sol.original.samples) == 12
end

# Samples the public sampler and returns its draws with the log density AdvancedHMC
# recorded for each, to compare against a closed-form posterior.
function sampled_log_densities(sys, disc; kwargs...)
    Random.seed!(1)
    sol = ahmc_bayesian_pinn_pde(
        sys, disc; pretrain_iters = 0, draw_samples = 12, numensemble = 4, kwargs...
    )
    return sol.original.samples, [stat.log_density for stat in sol.original.statistics]
end

# The target as `ahmc_bayesian_pinn_pde` assembles it, for gradient comparisons.
function assembled_target(prob, md, dataset_pde, dataset_bc, phystd, bcstd, l2std; D, phynewstd)
    nets = NeuralPDE.unique_networks(md.networks)
    lengths = [length(ext.getdefault(net.θ)) for net in nets]
    fns = map(nets) do net
        apply = ext.getdefault(net.NN)
        return (X, θ) -> apply(X, θ)
    end
    nθ = sum(lengths)
    data_phys = ext.build_physics_at_points(
        md.pdesys, dataset_pde, dataset_bc, fns, lengths, md, phystd, bcstd
    )
    quad = D === nothing ? nothing :
        ext.build_data_quadrature(md.pdesys, D, dataset_pde, fns, lengths, md)
    return ext.PDELogTargetDensity(
        nθ, prob, [observed(symbolic_container(prob), b.residual) for b in md.blocks],
        ext._block_stds(md.blocks, phystd, bcstd), [MvNormal(zeros(nθ), 4.0I)], 0,
        ext._merge_dataset(dataset_pde, dataset_bc), l2std, fns, lengths, phynewstd,
        data_phys, quad
    )
end

@testset "Integer scalar residual with dataset-point physics" begin
    @parameters t
    @variables u(..)
    pde = Differential(t)(u(t)) ~ 1
    bcs = [u(0.0) ~ 0.0]
    domains = [t ∈ Interval(0.0, 1.0)]
    @named batch = PDESystem([pde], bcs, domains, [t], [u(t)])
    @named scalar = PDESystem([pde, 1 ~ 1], bcs, domains, [t], [u(t)])
    data = [[0.25 0.25; 0.75 0.75]]
    disc = BayesianPINN(
        Lux.Chain(Lux.Dense(1, 1)), GridTraining(0.5);
        dataset = (data, nothing), rng = Xoshiro(1)
    )
    σ = 0.4
    phystd, bcstd, l2std = [0.3, σ], [0.5], [0.7]
    samples, log_densities = sampled_log_densities(
        scalar, disc; phystd, bcstd, l2std, saveats = [0.5]
    )

    function target(sys)
        prob = SciMLBase.discretize(sys, disc.pinn)
        return assembled_target(
            prob, NeuralPDE.pinn_metadata(prob), data, nothing, phystd, bcstd, l2std;
            D = nothing, phynewstd = Float64[]
        )
    end
    batch_target, scalar_target = target(batch), target(scalar)
    batch_density(θ) = LogDensityProblems.logdensity(batch_target, θ)
    scalar_density(θ) = LogDensityProblems.logdensity(scalar_target, θ)
    @test length(samples) == 12
    @test log_densities ≈ batch_density.(samples) .+ 3 * logpdf(Normal(0, σ), 0)
    θ = [0.7, -0.2]
    @test ForwardDiff.gradient(scalar_density, θ) ≈ ForwardDiff.gradient(batch_density, θ)
end

@testset "Unobserved dependent variables are empty observation matrices" begin
    @parameters x
    @variables u(..) v(..)
    Dx = Differential(x)
    @named sys = PDESystem(
        [Dx(u(x)) ~ v(x), Dx(v(x)) ~ 1.0], [u(0.0) ~ 1.0, v(0.0) ~ 0.0],
        [x ∈ Interval(0.0, 1.0)], [x], [u(x), v(x)]
    )
    chains = [Lux.Chain(Lux.Dense(1, 1)), Lux.Chain(Lux.Dense(1, 1))]
    prob = SciMLBase.discretize(
        sys, PhysicsInformedNN(chains, GridTraining(0.5); rng = Xoshiro(2))
    )
    md = NeuralPDE.pinn_metadata(prob)
    # Trial fields u = a*x + b and v = c*x + d, with θ = [a, b, c, d].
    fns = [(X, θ) -> reshape(θ[1] .* X[1, :] .+ θ[2], 1, :) for _ in 1:2]
    xu, xv = [0.25, 0.75], [0.4]
    du, dv, none = hcat([1.5, -0.5], xu), hcat([0.3], xv), zeros(0, 2)
    phystd, bcstd, l2std = [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]
    θ = [0.7, -0.2, 1.3, 0.4]

    # `v` has no boundary observations: `v(0) ~ 0` has no points.
    function bc_unobserved((a, b, c, d))
        return sum(logpdf(Normal(0, 0.3), a - (c * x + d)) for x in [xu; xv]) +
            sum(logpdf(Normal(0, 0.4), c - 1) for _ in xv) +
            sum(logpdf(Normal(0, 0.5), b - 1) for _ in xu)
    end
    # `v` has no interior observations: `Dx(v) ~ 1` has no points.
    pde_unobserved((a, b, c, d)) = sum(logpdf(Normal(0, 0.3), a - (c * x + d)) for x in xu)
    for (dataset_pde, dataset_bc, reference) in (
            ([du, dv], [du, none], bc_unobserved),
            ([du, none], nothing, pde_unobserved),
        )
        ll = ext.build_physics_at_points(
            sys, dataset_pde, dataset_bc, fns, [2, 2], md, phystd, bcstd
        )
        @test ll(θ) ≈ reference(θ) rtol = 1.0e-8
        @test ForwardDiff.gradient(ll, θ) ≈ ForwardDiff.gradient(reference, θ) rtol = 1.0e-8
    end

    function l2(θ, stds)
        target = ext.PDELogTargetDensity(
            4, prob, (), Float64[], [MvNormal(zeros(4), I)], 0,
            [du, none], stds, fns, [2, 2], Float64[], nothing, nothing
        )
        return ext.L2LossData(target, θ)
    end
    l2_reference((a, b)) = sum(logpdf(Normal(a * x + b, 0.7), y) for (y, x) in eachrow(du))
    @test l2(θ, l2std) ≈ l2_reference(θ) rtol = 1.0e-8
    @test ForwardDiff.gradient(θ -> l2(θ, l2std), θ) ≈
        ForwardDiff.gradient(l2_reference, θ) rtol = 1.0e-8

    # The noise scale of a term without points is still checked.
    @test l2(θ, [0.7, -0.8]) == -Inf
    for σ in (0.0, -0.4, NaN, Inf)
        @test ext.build_physics_at_points(
            sys, [du, none], nothing, fns, [2, 2], md, [0.3, σ], bcstd
        )(θ) == -Inf
    end
    @test ext.residual_logpdf(Any[], 0.3) == 0
    @test ext.residual_logpdf(Float64[], -0.3) == -Inf

    D = Dict(Dx(u(x)) => Symbolics.variable(:diff_u))
    @test_throws ArgumentError ext.build_physics_at_points(
        sys, [du, nothing], nothing, fns, [2, 2], md, phystd, bcstd
    )
    @test_throws ArgumentError ext.build_data_quadrature(
        sys, D, [du, nothing], fns, [2, 2], md
    )
    for dataset in (([du, nothing], nothing), ([du, dv], [du, nothing]))
        disc = BayesianPINN(chains, GridTraining(0.5); dataset, rng = Xoshiro(2))
        @test_throws ArgumentError ahmc_bayesian_pinn_pde(sys, disc)
    end

    # Full posterior: N(0, 2²) priors, the collocation residuals on x = 0.5, 1 and the
    # two scalar boundary residuals, then the observation and dataset-point terms.
    collocation((a, b, c, d)) =
        sum(logpdf(Normal(0, 0.3), a - (c * x + d)) for x in (0.5, 1.0)) +
        2 * logpdf(Normal(0, 0.4), c - 1) + logpdf(Normal(0, 0.5), b - 1) +
        logpdf(Normal(0, 0.6), d)
    prior(θ) = sum(logpdf.(Normal(0, 2), θ))
    function observations((a, b, c, d), udata, vdata)
        return sum(logpdf(Normal(a * x + b, 0.7), y) for (y, x) in eachrow(udata)) +
            sum(logpdf(Normal(c * x + d, 0.8), y) for (y, x) in eachrow(vdata); init = 0.0)
    end
    for (dataset_pde, dataset_bc, udata, vdata, dataset_physics) in (
            ([du, dv], [du, none], [du; du], dv, bc_unobserved),
            ([du, none], nothing, du, none, pde_unobserved),
        )
        posterior(θ) = prior(θ) + collocation(θ) + observations(θ, udata, vdata) +
            dataset_physics(θ)
        disc = BayesianPINN(
            chains, GridTraining(0.5); dataset = (dataset_pde, dataset_bc), rng = Xoshiro(2)
        )
        samples, logdensities = sampled_log_densities(
            sys, disc; saveats = [0.5], phystd, bcstd, l2std
        )
        @test length(samples) == 12
        @test logdensities ≈ posterior.(samples) rtol = 1.0e-8

        target = assembled_target(
            prob, md, dataset_pde, dataset_bc, phystd, bcstd, l2std;
            D = nothing, phynewstd = Float64[]
        )
        density(θ) = LogDensityProblems.logdensity(target, θ)
        @test density(θ) ≈ posterior(θ) rtol = 1.0e-8
        @test ForwardDiff.gradient(density, θ) ≈ ForwardDiff.gradient(posterior, θ) rtol = 1.0e-8
    end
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
    # `x[1] * x[2]` appears outside any dependent-variable term.
    @named sys = PDESystem(
        D1(u(x)) + D2(u(x)) + u(x) ~ xs[1] * xs[2], [u([0.0, xs[2]]) ~ 0.0],
        [xs[1] ∈ Interval(0.0, 1.0), xs[2] ∈ Interval(0.0, 1.0)], [x], [u(x)]
    )
    chain = Lux.Chain(Lux.Dense(2, 1))
    prob = SciMLBase.discretize(
        sys, PhysicsInformedNN(chain, GridTraining(0.5); rng = Xoshiro(4))
    )
    md = NeuralPDE.pinn_metadata(prob)
    # Columns are [u, x[1], x[2]].
    data = [0.4 0.2 0.3; -0.1 0.8 0.6]
    data_bc = [0.2 0.0 0.25]
    # Trial field u = a*x1 + b*x2 + c, with θ = [a, b, c].
    fns = [(X, θ) -> reshape(θ[1] .* X[1, :] .+ θ[2] .* X[2, :] .+ θ[3], 1, :)]
    phystd, bcstd, l2std, phynewstd = [0.3], [0.5], [0.7], [0.45]
    θ = [0.7, -0.2, 1.3]
    D = Dict(
        D1(u(x)) => Symbolics.variable(:diff_1), D2(u(x)) => Symbolics.variable(:diff_2)
    )

    field((a, b, c), x1, x2) = a * x1 + b * x2 + c
    pde_residual(θ, x1, x2) = θ[1] + θ[2] + field(θ, x1, x2) - x1 * x2
    dataset_physics(θ) =
        sum(logpdf(Normal(0, 0.3), pde_residual(θ, x1, x2)) for (_, x1, x2) in eachrow(data)) +
        logpdf(Normal(0, 0.5), field(θ, 0.0, 0.25))
    # The operator-masking term pins `u(x)` to the observed value.
    quadrature((a, b)) = sum(
        logpdf(Normal(0, 0.45), a + b + y - x1 * x2) for (y, x1, x2) in eachrow(data)
    )

    ll = ext.build_physics_at_points(
        md.pdesys, [data], [data_bc], fns, [3], md, phystd, bcstd
    )
    @test ll(θ) ≈ dataset_physics(θ) rtol = 1.0e-8
    @test ForwardDiff.gradient(ll, θ) ≈ ForwardDiff.gradient(dataset_physics, θ) rtol = 1.0e-8
    quad = ext.build_data_quadrature(md.pdesys, D, [data], fns, [3], md)
    @test quad(θ, phynewstd) ≈ quadrature(θ) rtol = 1.0e-8
    @test ForwardDiff.gradient(θ -> quad(θ, phynewstd), θ) ≈
        ForwardDiff.gradient(quadrature, θ) rtol = 1.0e-8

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
    posterior(θ) = sum(logpdf.(Normal(0, 2), θ)) + collocation(θ) + observations(θ) +
        dataset_physics(θ) + quadrature(θ)

    disc = BayesianPINN(
        chain, GridTraining(0.5); dataset = ([data], [data_bc]), rng = Xoshiro(4)
    )
    samples, logdensities = sampled_log_densities(
        sys, disc; saveats = [0.5, 0.5], phystd, bcstd, l2std, phynewstd,
        Dict_differentials = D
    )
    @test length(samples) == 12
    @test logdensities ≈ posterior.(samples) rtol = 1.0e-8

    target = assembled_target(
        prob, md, [data], [data_bc], phystd, bcstd, l2std; D, phynewstd
    )
    density(θ) = LogDensityProblems.logdensity(target, θ)
    @test density(θ) ≈ posterior(θ) rtol = 1.0e-8
    @test ForwardDiff.gradient(density, θ) ≈ ForwardDiff.gradient(posterior, θ) rtol = 1.0e-8

    # One column per scalar component is required.
    short = BayesianPINN(
        chain, GridTraining(0.5); dataset = ([data[:, 1:2]], nothing), rng = Xoshiro(4)
    )
    @test_throws ArgumentError ahmc_bayesian_pinn_pde(sys, short; saveats = [0.5, 0.5])
end
