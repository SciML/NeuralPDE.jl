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
