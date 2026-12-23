using NeuralPDE, Lux, Distributions, SciMLBase, Test
using OptimizationOptimisers: Adam
using Random: AbstractRNG
using SymbolicIndexingInterface: getu

# Regression test for SciML/NeuralPDE.jl#1156: SDEPINN must enforce the initial density
# on the whole spatial domain, not only at `u0`.
#
# For f = 0 and g = 1 on [-1, 1] with zero-flux boundaries, every member of
#     p(x, t) = 1/2 + a sin(πx/2) exp(-π²t/8)
# solves the Fokker-Planck equation, integrates to one and has p(0, 0) = 1/2, so a
# condition at u0 = 0 alone cannot tell them apart. Only a = 0 matches Uniform(-1, 1).
struct InitialDensityCounterexample <: Lux.AbstractLuxLayer
    a::Float64
end

Lux.initialparameters(::AbstractRNG, m::InitialDensityCounterexample) = (a = [m.a],)

function (m::InitialDensityCounterexample)(xt, ps, st)
    x, t = xt[1:1, :], xt[2:2, :]
    return 0.5 .+ ps.a[1] .* sin.(π .* x ./ 2) .* exp.(-π^2 .* t ./ 8), st
end

function initial_condition_data(distrib, x_0, x_end; amplitude = 0.0, dx = 0.1)
    prob = SDEProblem(
        (u, p, t) -> 0.0, (u, p, t) -> 1.0, (x_0 + x_end) / 2, (0.0, 1.0)
    )
    alg = SDEPINN(;
        chain = InitialDensityCounterexample(amplitude), x_0, x_end, distrib, dx,
    )
    pdesys = NeuralPDE._sdepinn_pdesystem(prob, alg)
    disc = PhysicsInformedNN(alg.chain, NeuralPDE._sdepinn_training_strategy(prob, alg))
    opt_prob = discretize(pdesys, disc; adtype = alg.adtype)
    md = pinn_metadata(opt_prob)
    ic = only(
        filter(
            b -> b.kind === :bc && length(b.ivs) == 1 && string(only(b.ivs)) == "X",
            md.blocks,
        )
    )
    xs = vec(getu(opt_prob, ic.xs)(opt_prob))
    residuals = vec(getu(opt_prob, ic.residual)(opt_prob))
    weights = ic.w === nothing ? fill(1 / ic.npoints, ic.npoints) : vec(getu(opt_prob, ic.w)(opt_prob))
    widths = (x_end - x_0) .* weights
    return (; ic, xs, widths, residuals, loss = sum(weights .* abs2.(residuals)), md)
end

@testset "SDEPINN enforces the initial density on the whole spatial domain" begin
    xs = -1.0:0.1:1.0

    exact = initial_condition_data(Uniform(-1, 1), -1.0, 1.0)
    @test string.(exact.ic.ivs) == ["X"]
    @test exact.ic.npoints == length(xs)
    @test exact.loss < 1.0e-20
    @test all(x -> -1.0 < x < 1.0, exact.xs)

    endpoint_blocks = filter(
        b -> b.kind === :bc && any(iv -> string(iv) == "T", b.ivs), exact.md.blocks
    )
    @test length(endpoint_blocks) == 2

    counterexample = initial_condition_data(Uniform(-1, 1), -1.0, 1.0; amplitude = 0.1)
    @test counterexample.loss > 1.0e-3
end

@testset "SDEPINN samples endpoint-singular initial densities inside the domain" begin
    beta = initial_condition_data(Beta(0.75, 0.75), 0.0, 1.0)
    @test all(x -> 0.0 < x < 1.0, beta.xs)
    @test all(isfinite, beta.residuals)
    @test isfinite(beta.loss)
end

@testset "SDEPINN resolves narrow initial densities on either grid alignment" begin
    distrib = Normal(0.5, 0.01)
    for x_0 in (-1.0, -1.025)
        data = initial_condition_data(distrib, x_0, 2.0; dx = 0.05)
        sampled_mass = sum(data.widths .* pdf.(distrib, data.xs))
        expected_mass = cdf(distrib, 2.0) - cdf(distrib, x_0)
        @test sampled_mass ≈ expected_mass
    end
end

@testset "SDEPINN conditions the initial density on the spatial domain" begin
    distrib = Uniform(-2, 2)
    conditioned = NeuralPDE._sdepinn_condition_initial_distribution(distrib, -1.0, 1.0)
    @test all(x -> pdf(conditioned, x) == 0.5, -1.0:0.1:1.0)
    @test cdf(conditioned, 1.0) - cdf(conditioned, -1.0) == 1.0

    data = initial_condition_data(distrib, -1.0, 1.0)
    @test data.loss < 1.0e-20

    prob = SDEProblem((u, p, t) -> 0.0, (u, p, t) -> 1.0, 0.0, (0.0, 1.0))
    zero_mass_alg = SDEPINN(;
        chain = InitialDensityCounterexample(0.0), x_0 = -1.0, x_end = 1.0,
        distrib = Uniform(2.0, 3.0),
    )
    @test_throws ArgumentError NeuralPDE._sdepinn_pdesystem(prob, zero_mass_alg)
end

@testset "SDEPINN resolves narrow mixture components after conditioning" begin
    peaks = (Normal(-0.5, 0.01), Normal(0.5, 0.01))
    distrib = MixtureModel([peaks..., Normal(5.0, 0.01)])
    data = initial_condition_data(distrib, -1.0, 1.0; dx = 0.05)
    targets = 0.5 .- data.residuals # the fixed "network" is 1/2
    @test targets ≈ (pdf.(peaks[1], data.xs) .+ pdf.(peaks[2], data.xs)) ./ 2
    @test sum(data.widths .* targets) ≈ 1
end

@testset "SDEPINN bounds the initial grid for narrow mixture peaks" begin
    peaks = [Normal(-1.0, 1.0e-6), Normal(1.0, 1.0e-6)]
    distrib = MixtureModel(peaks, [0.99, 0.01])
    x_end = 2.0
    for x_0 in (-2.0, -2.025)
        prob = SDEProblem((u, p, t) -> 0.0, (u, p, t) -> 1.0, 0.0, (0.0, 1.0))
        alg = SDEPINN(; chain = InitialDensityCounterexample(0.0), x_0, x_end, distrib)
        strategy = NeuralPDE._sdepinn_training_strategy(prob, alg)
        npoints = NeuralPDE.collocation_count(strategy, :bc, [1], ([x_0], [x_end]), [Set{Float64}()])
        @assert npoints <= 512 "The initial grid has $npoints points"

        data = initial_condition_data(distrib, x_0, x_end; dx = alg.dx)
        @test data.ic.npoints == npoints
        @test all(>(0), data.widths)
        @test sum(data.widths) ≈ x_end - x_0
        for peak in peaks
            center = mean(peak)
            σ = std(peak)
            @test any(x -> center - σ < x < center, data.xs)
            @test any(x -> center < x < center + σ, data.xs)
        end
        enclosed_mass = cdf(distrib, x_end) - cdf(distrib, x_0)
        @test sum(data.widths .* (0.5 .- data.residuals)) ≈ enclosed_mass rtol = 1.0e-4
    end
end

@testset "SDEPINN plans normalization for tail-conditioned densities" begin
    prior = Normal()
    lower = NeuralPDE._sdepinn_condition_initial_distribution(prior, -10.0, -9.0)
    upper = NeuralPDE._sdepinn_condition_initial_distribution(prior, 9.0, 10.0)
    for p in (0.01, 0.25, 0.5, 0.75, 0.99)
        @test quantile(upper, p) ≈ -quantile(lower, 1 - p)
        @test cdf(upper, quantile(upper, p)) ≈ p
    end

    mixture = MixtureModel([Normal(0.0, 0.1), Normal(1.0, 0.1)])
    affine_normal = Distributions.AffineDistribution(0.0, 1.0, Normal())
    affine_exp = Distributions.AffineDistribution(1.0, 2.0, Exponential(1.0))

    conditioned_affine = NeuralPDE._sdepinn_condition_initial_distribution(
        affine_normal, 9.0, 10.0
    )
    for p in (0.01, 0.25, 0.5, 0.75, 0.99)
        @test quantile(conditioned_affine, p) ≈ quantile(upper, p)
        @test cdf(conditioned_affine, quantile(conditioned_affine, p)) ≈ p
    end
    for p in (1.0e-8, 1 - 1.0e-8)
        @test quantile(conditioned_affine, p) ≈ quantile(upper, p)
        @test cdf(conditioned_affine, quantile(conditioned_affine, p)) ≈ p rtol = 1.0e-5
    end
    @test cquantile(conditioned_affine, 1.0e-8) ≈ quantile(upper, 1 - 1.0e-8)

    for (distrib, lo, hi) in (
            (prior, 9.0, 10.0),
            (prior, -10.0, -9.0),
            (affine_normal, 9.0, 10.0),
            (affine_exp, 80.0, 82.0),
            (mixture, 0.9, 1.1),
        )
        @testset "$(typeof(distrib).name.name) $lo to $hi" begin
            conditioned = NeuralPDE._sdepinn_condition_initial_distribution(distrib, lo, hi)
            rule = NeuralPDE.resolve_norm_loss_alg(nothing, lo, hi, conditioned)
            mass = NeuralPDE.normalization_mass((x, d) -> pdf(d, x), lo, hi, conditioned, rule)
            @test mass ≈ 1.0 rtol = 1.0e-4

            prob = SDEProblem(
                (u, p, t) -> 0.0, (u, p, t) -> 1.0, (lo + hi) / 2, (0.0, 1.0)
            )
            alg = SDEPINN(;
                chain = InitialDensityCounterexample(0.0), x_0 = lo, x_end = hi,
                distrib, Nt = 1, optimalg = Adam(),
            )
            sol, _ = SciMLBase.__solve(prob, alg; maxiters = 1)
            @test isfinite(sol.objective)
        end
    end
end
