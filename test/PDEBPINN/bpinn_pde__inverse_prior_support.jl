using AdvancedHMC, Distributions, ForwardDiff, LogDensityProblems, Lux, MCMCChains,
    ModelingToolkit, NeuralPDE, Random, SciMLBase, Test
using DomainSets: Interval
using LinearAlgebra: I
using SymbolicIndexingInterface: observed, symbolic_container

const BPINN_RATE_CALLS = Ref(0)
function bpinn_positive_rate(k)
    BPINN_RATE_CALLS[] += 1
    return k > zero(k) ? k : throw(DomainError(k, "rate must be positive"))
end
@register_symbolic bpinn_positive_rate(k)

# Record the coefficient values the physics residual is evaluated at, in call order.
const BPINN_START_LOG = (a = Float64[], b = Float64[])
bpinn_primal(x) = x isa ForwardDiff.Dual ? bpinn_primal(ForwardDiff.value(x)) : x
function bpinn_record_a(k)
    push!(BPINN_START_LOG.a, bpinn_primal(k))
    return k
end
function bpinn_record_b(k)
    push!(BPINN_START_LOG.b, bpinn_primal(k))
    return k
end
@register_symbolic bpinn_record_a(k)
@register_symbolic bpinn_record_b(k)

@testset "Bayesian PDE inverse initialization respects prior support" begin
    @parameters x t k
    @variables u(..)
    prior = Beta(2, 2)
    for (k0, pretrain_iters) in ((0.25, 0), (2.0, 3), (nothing, 0), (nothing, 3))
        @named sys = PDESystem(
            Differential(t)(u(x, t)) ~ k * x, [u(x, 0.0) ~ 0.0],
            [x ∈ Interval(0.0, 1.0), t ∈ Interval(0.0, 1.0)], [x, t], [u(x, t)],
            [k]; initial_conditions = k0 === nothing ? Dict() : Dict(k => k0)
        )
        data = [0.05 0.5 0.2; 0.12 0.8 0.3]
        disc = BayesianPINN(
            Lux.Chain(Lux.Dense(2, 1; use_bias = false)), GridTraining(0.5);
            param_estim = true, dataset = ([data], nothing), rng = Xoshiro(103)
        )
        function fit(phystd)
            Random.seed!(103)
            return ahmc_bayesian_pinn_pde(
                sys, disc; param = [prior], pretrain_iters,
                draw_samples = 12, numensemble = 4, saveats = [0.5, 0.5],
                phystd, bcstd = [0.3], l2std = [0.3]
            )
        end
        sol = fit([0.3])
        coefficients = last.(sol.original.samples)
        @test length(coefficients) == 12
        @test 0 < minimum(coefficients) <= maximum(coefficients) < 1
        @test all(isfinite, logpdf.(prior, coefficients))
        if k0 === 0.25
            @test_throws "`phystd`" fit([0.0])
            # An infinite observation passes the argument checks and is caught by the
            # check on the starting density.
            infinite = BayesianPINN(
                Lux.Chain(Lux.Dense(2, 1; use_bias = false)), GridTraining(0.5);
                param_estim = true, dataset = ([[Inf 0.5 0.2]], nothing), rng = Xoshiro(103)
            )
            @test_throws "Bayesian PDE initial log density is" ahmc_bayesian_pinn_pde(
                sys, infinite; param = [prior], pretrain_iters, draw_samples = 12,
                saveats = [0.5, 0.5], phystd = [0.3], bcstd = [0.3], l2std = [0.3]
            )
        end
    end
end

# `missing` and `nothing` are placeholders for "no value" in a coefficient default or an
# `initial_conditions` entry: the start is the ordered prior median, like a bare parameter,
# while a concrete start of the next coefficient is kept.
@testset "Bayesian PDE inverse coefficient placeholders are treated as unset" begin
    priors = [Uniform(2, 4), Beta(2, 2)]
    for kind in (:bare, :missing_default, :nothing_condition, :missing_condition),
            pretrain_iters in (0, 3)

        @testset "$kind, pretrain_iters = $pretrain_iters" begin
            @parameters t b
            @variables u(..)
            conditions = Dict{Any, Any}(b => 0.25)
            if kind === :bare
                @parameters a
            elseif kind === :missing_default
                @parameters a = missing
            elseif kind === :nothing_condition
                @parameters a
                conditions[a] = nothing
            else
                @parameters a
                conditions[a] = missing
            end
            @named sys = PDESystem(
                Differential(t)(u(t)) ~ bpinn_record_a(a) + bpinn_record_b(b),
                [u(0.0) ~ 0.0], [t ∈ Interval(0.0, 1.0)], [t], [u(t)], [a, b];
                initial_conditions = conditions
            )
            disc = BayesianPINN(
                Lux.Chain(Lux.Dense(1, 1; use_bias = false)), GridTraining(0.5);
                param_estim = true, dataset = ([[0.05 0.5; 0.12 0.8]], nothing),
                rng = Xoshiro(103)
            )
            empty!(BPINN_START_LOG.a)
            empty!(BPINN_START_LOG.b)
            Random.seed!(103)
            sol = ahmc_bayesian_pinn_pde(
                sys, disc; param = priors, pretrain_iters, draw_samples = 12,
                numensemble = 4, saveats = [0.5], phystd = [0.3], bcstd = [0.3],
                l2std = [0.3]
            )
            # The first physics evaluation starts the placeholder coefficient at the
            # median of its own (first) prior and the concrete coefficient at its
            # declared value.
            @test first(BPINN_START_LOG.a) == 3.0
            @test first(BPINN_START_LOG.b) == 0.25
            samples = sol.original.samples
            @test length(samples) == 12
            @test all(s -> 2 < s[end - 1] < 4 && 0 < s[end] < 1, samples)
        end
    end
end

# A proposal outside the prior support must be rejected with -Inf before any
# physics evaluation: the registered coefficient throws for nonpositive k.
@testset "PDE target density rejects out-of-support proposals first" begin
    ext = Base.get_extension(NeuralPDE, :NeuralPDEBPINNExt)
    @parameters x k
    @variables u(..)
    @named sys = PDESystem(
        Differential(x)(u(x)) ~ bpinn_positive_rate(k) * u(x), [u(0.0) ~ 1.0],
        [x ∈ Interval(0.0, 1.0)], [x], [u(x)], [k];
        initial_conditions = Dict(k => 1.0)
    )
    disc = PhysicsInformedNN(
        Lux.Chain(Lux.Dense(1, 1; use_bias = false)), GridTraining(0.5);
        param_estim = true, rng = Xoshiro(1)
    )
    prob = SciMLBase.discretize(sys, disc)
    md = NeuralPDE.pinn_metadata(prob)
    stds = ext._block_stds(md.blocks, [0.3], [0.4])
    fns = [observed(symbolic_container(prob), b.residual) for b in md.blocks]
    priors = Distributions.Distribution[MvNormal(zeros(1), I), LogNormal(0.0, 1.0)]
    target = ext.PDELogTargetDensity(
        2, prob, fns, stds, priors, 1, nothing, Float64[], (), [1]
    )
    density(θ) = LogDensityProblems.logdensity(target, θ)
    @test isfinite(density([0.5, 1.0]))
    @test all(isfinite, ForwardDiff.gradient(density, [0.5, 1.0]))
    BPINN_RATE_CALLS[] = 0
    @test density([0.5, -1.0]) == -Inf
    @test BPINN_RATE_CALLS[] == 0
    # At the boundary `k = 0` a ForwardDiff dual turns the LogNormal logpdf into `NaN`.
    for k in (-1.0, 0.0)
        BPINN_RATE_CALLS[] = 0
        @test ForwardDiff.gradient(density, [0.5, k]) == zeros(2)
        @test BPINN_RATE_CALLS[] == 0
    end
    @test LogDensityProblems.capabilities(target) == LogDensityProblems.LogDensityOrder{0}()
end

@testset "Bayesian PDE inverse coefficients require continuous univariate priors" begin
    @parameters x a b
    @variables u(..)
    @named sys = PDESystem(
        Differential(x)(u(x)) ~ a + b, [u(0.0) ~ 0.0], [x ∈ Interval(0.0, 1.0)], [x],
        [u(x)], [a, b]
    )
    disc = BayesianPINN(
        Lux.Chain(Lux.Dense(1, 1)), GridTraining(0.5);
        param_estim = true, dataset = ([[0.5 0.5; 1.0 1.0]], nothing), rng = Xoshiro(103)
    )
    @testset "$(nameof(typeof(prior)))" for prior in (
            Bernoulli(0.5), Poisson(2.0), MvNormal(zeros(1), I),
        )
        @test_throws(
            ["ArgumentError", "`b` must be a continuous univariate distribution"],
            ahmc_bayesian_pinn_pde(
                sys, disc; param = [Normal(0.0, 2.0), prior], draw_samples = 4,
                saveats = [0.5], phystd = [0.4], bcstd = [0.4], l2std = [0.4]
            )
        )
    end
end

# `additional_loss` enters the Adam warm start and not the sampled density, so it observes
# exactly the parameters Adam visits.
@testset "Bayesian PDE inverse warm start keeps coefficients fixed" begin
    @parameters x k
    @variables u(..)
    start = 0.005
    @named sys = PDESystem(
        Differential(x)(u(x)) ~ 10.0 + bpinn_positive_rate(k), [u(0.0) ~ 0.0],
        [x ∈ Interval(0.0, 1.0)], [x], [u(x)], [k];
        initial_conditions = Dict(k => start)
    )
    coefficients, weights = Float64[], Vector{Float64}[]
    function record(phi, θ, p)
        push!(coefficients, bpinn_primal(only(p)))
        push!(weights, bpinn_primal.(θ.u))
        return zero(eltype(θ.u))
    end
    disc = BayesianPINN(
        Lux.Chain(Lux.Dense(1, 1)), GridTraining(0.5); additional_loss = record,
        param_estim = true, dataset = ([[0.05 0.5; 0.1 1.0]], nothing), rng = Xoshiro(103)
    )
    Random.seed!(103)
    sol = ahmc_bayesian_pinn_pde(
        sys, disc; param = [LogNormal(log(start), 1.0)], pretrain_iters = 3,
        draw_samples = 12, numensemble = 4, saveats = [0.5], phystd = [0.3],
        bcstd = [0.3], l2std = [0.3]
    )
    @test !isempty(coefficients)
    @test all(==(start), coefficients)
    @test first(weights) != last(weights)
    @test length(sol.original.samples) == 12
    @test all(s -> last(s) > 0, sol.original.samples)
end
