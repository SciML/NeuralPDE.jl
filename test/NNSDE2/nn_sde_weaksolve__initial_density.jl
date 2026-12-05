using NeuralPDE, Lux, Distributions, SciMLBase, Statistics, Test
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
    return (; ic, xs, residuals, loss = mean(abs2, residuals), md)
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
        grid_step = data.xs[2] - data.xs[1]
        sampled_mass = grid_step * sum(pdf.(distrib, data.xs))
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

# A third of the mass is outside [-1, 1], so the mixture is conditioned. Both peaks left in
# the domain are 50 standard deviations from its ends and far narrower than `dx`.
@testset "SDEPINN resolves narrow mixture components after conditioning" begin
    peaks = (Normal(-0.5, 0.01), Normal(0.5, 0.01))
    distrib = MixtureModel([peaks..., Normal(5.0, 0.01)])
    data = initial_condition_data(distrib, -1.0, 1.0; dx = 0.05)
    targets = 0.5 .- data.residuals # the fixed "network" is 1/2
    @test targets ≈ (pdf.(peaks[1], data.xs) .+ pdf.(peaks[2], data.xs)) ./ 2
    grid_step = data.xs[2] - data.xs[1]
    @test grid_step * sum(targets) ≈ 1
end
