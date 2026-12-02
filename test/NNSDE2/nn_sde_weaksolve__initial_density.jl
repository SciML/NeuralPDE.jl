using NeuralPDE, Lux, Distributions, SciMLBase, Statistics, Test, Zygote
using Integrals: GaussLegendre
using Random: AbstractRNG
using SymbolicIndexingInterface: getp, getu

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

Lux.initialparameters(::AbstractRNG, m::InitialDensityCounterexample) = (a = [m.a], offset = [0.5])

function (m::InitialDensityCounterexample)(xt, ps, st)
    x, t = xt[1:1, :], xt[2:2, :]
    return ps.offset[1] .+ ps.a[1] .* sin.(π .* x ./ 2) .* exp.(-π^2 .* t ./ 8), st
end

@testset "SDEPINN enforces the initial density on the whole spatial domain" begin
    prob = SDEProblem((u, p, t) -> 0.0, (u, p, t) -> 1.0, 0.0, (0.0, 1.0))
    xs = -1.0:0.1:1.0

    function initial_condition(a)
        alg = SDEPINN(;
            chain = InitialDensityCounterexample(a), x_0 = -1.0, x_end = 1.0,
            distrib = Uniform(-1, 1), dx = step(xs),
        )
        pdesys = NeuralPDE._sdepinn_pdesystem(prob, alg)
        disc = PhysicsInformedNN(alg.chain, GridTraining([alg.dx, 1 / alg.Nt]))
        opt_prob = discretize(pdesys, disc; adtype = alg.adtype)
        # The boundary conditions in T are the zero-flux conditions; the remaining one is
        # the initial condition.
        md = pinn_metadata(opt_prob)
        ic = only(filter(b -> b.kind === :bc && !any(iv -> string(iv) == "T", b.ivs), md.blocks))
        return ic, mean(abs2, getu(opt_prob, ic.residual)(opt_prob))
    end

    ic, loss_exact = initial_condition(0.0)
    @test string.(ic.ivs) == ["X"]
    @test ic.npoints == length(xs)
    @test loss_exact < 1.0e-20

    _, loss_counterexample = initial_condition(0.1)
    @test loss_counterexample > 1.0e-3
end

@testset "SDEPINN finite, conservative initial targets" begin
    prob = SDEProblem((u, p, t) -> 0.0, (u, p, t) -> 1.0, 0.5, (0.0, 1.0))

    function initial_targets(x_0, x_end; kwargs...)
        alg = SDEPINN(; chain = InitialDensityCounterexample(0.0), x_0, x_end, kwargs...)
        pdesys = NeuralPDE._sdepinn_pdesystem(prob, alg)
        disc = PhysicsInformedNN(alg.chain, GridTraining([alg.dx, 1 / alg.Nt]))
        opt_prob = discretize(pdesys, disc; adtype = alg.adtype)
        ic = only(filter(b -> b.kind === :bc && string.(b.ivs) == ["X"], pinn_metadata(opt_prob).blocks))
        residuals = vec(getu(opt_prob, ic.residual)(opt_prob))
        xs = vec(getp(opt_prob, ic.xs)(opt_prob))
        edges = [x_0; (xs[1:(end - 1)] .+ xs[2:end]) ./ 2; x_end]
        return opt_prob, residuals, edges
    end

    for shape in (0.5, 0.75)
        distrib = Beta(shape, shape)
        opt_prob, residuals, edges = initial_targets(0.0, 1.0; distrib)
        @test all(isfinite, residuals)
        objective(θ) = opt_prob.f(θ, opt_prob.p)
        @test isfinite(objective(opt_prob.u0))
        @test all(isfinite, only(Zygote.gradient(objective, opt_prob.u0)))
        @test (0.5 .- residuals) .* diff(edges) ≈ diff(cdf.(distrib, edges))
    end

    for x_0 in (-1.0, -1.025)
        _, residuals, edges = initial_targets(x_0, 2.0)
        masses = (0.5 .- residuals) .* diff(edges)
        @test masses ≈ diff(cdf.(Normal(0.5, 0.01), edges))
        @test sum(masses) ≈ 1.0
    end

    _, residuals, edges = initial_targets(-1.0, 1.0; distrib = Uniform(-2, 2))
    @test 0.5 .- residuals ≈ fill(0.5, length(residuals))
    @test sum((0.5 .- residuals) .* diff(edges)) ≈ 1.0

    normal = Normal()
    _, residuals, edges = initial_targets(10.0, 11.0; distrib = normal)
    masses = (0.5 .- residuals) .* diff(edges)
    tail = ccdf.(normal, edges)
    @test first(masses) ≈ (tail[1] - tail[2]) / (first(tail) - last(tail))
    @test sum(masses) ≈ 1.0

    tail_start = 100_000.0
    _, residuals, edges = initial_targets(tail_start, 100_000.00008; distrib = normal, dx = 0.00004)
    masses = (0.5 .- residuals) .* diff(edges)
    shifted = edges .- tail_start
    scaled_density(x, _) = exp(-x * (tail_start + x / 2))
    expected = map(zip(shifted, Iterators.drop(shifted, 1))) do interval
        return solve(IntegralProblem(scaled_density, interval), GaussLegendre(n = 16))[1]
    end
    @test masses ≈ expected ./ sum(expected) rtol = 5.0e-6

    for width in (1.0e-18, 1.0e-14), distrib in (Uniform(-1, 1), normal)
        _, residuals, _ = initial_targets(0.0, width; distrib, dx = width / 4)
        @test 0.5 .- residuals ≈ fill(inv(width), length(residuals))
    end

    censored_normal = censored(normal, 0.0, 1.0)
    _, residuals, edges = initial_targets(0.0, 1.0; distrib = censored_normal)
    masses = (0.5 .- residuals) .* diff(edges)
    @test masses ≈ diff([0.0; cdf.(normal, edges[2:(end - 1)]); 1.0])
    @test first(masses) ≈ cdf(normal, edges[2])
    @test last(masses) ≈ ccdf(normal, edges[end - 1])
    @test sum(masses) ≈ 1.0

    _, shifted_residuals, shifted_edges = initial_targets(1.0, 2.0; distrib = 1 + censored_normal)
    @test (0.5 .- shifted_residuals) .* diff(shifted_edges) ≈ masses

    _, reflected_residuals, reflected_edges = initial_targets(1.0, 2.0; distrib = 2 + (-censored_normal))
    @test (0.5 .- reflected_residuals) .* diff(reflected_edges) ≈ reverse(masses)

    _, wrapped_residuals, _ = initial_targets(0.0, 1.0; distrib = MixtureModel([censored_normal]))
    @test wrapped_residuals ≈ residuals

    mixture = MixtureModel([censored_normal, censored(normal, 0.1, 1.0)], [0.3, 0.7])
    _, mixed_residuals, _ = initial_targets(0.0, 1.0; distrib = mixture)
    @test (0.5 - first(mixed_residuals)) * (edges[2] - edges[1]) ≈ 0.3 * cdf(normal, edges[2])

    inner_mixture = MixtureModel([censored_normal, censored(normal, 0.5, 1.0)])
    nested_censor = censored(inner_mixture, 0.25, 0.75)
    _, residuals, edges = initial_targets(0.5, 0.75; distrib = nested_censor)
    expected = diff([0.5 * cdf(normal, 0.5); cdf.(normal, edges[2:(end - 1)]); 1.0])
    @test (0.5 .- residuals) .* diff(edges) ≈ expected ./ sum(expected)

    shifted_mixture = 1 + MixtureModel([censored_normal, censored(normal, 0.1, 1.0)])
    _, residuals, edges = initial_targets(1.1, 2.0; distrib = shifted_mixture)
    expected = diff([0.5 * cdf(normal, 0.1); cdf.(normal, edges[2:(end - 1)] .- 1); 1.0])
    @test (0.5 .- residuals) .* diff(edges) ≈ expected ./ sum(expected)

    distrib = DiscreteNonParametric([0.0, 0.5, 1.0], [0.25, 0.5, 0.25])
    _, residuals, edges = initial_targets(0.0, 1.0; distrib)
    masses = (0.5 .- residuals) .* diff(edges)
    @test first(masses) ≈ 0.25
    @test sum(masses) ≈ 1.0

    a = nextfloat(1.0)
    b = nextfloat(a)
    @test_throws ArgumentError initial_targets(a, b; distrib = Uniform(a, b), dx = b - a)
    @test_throws ArgumentError initial_targets(0.0, 1.0; distrib = Uniform(2, 3))
end
