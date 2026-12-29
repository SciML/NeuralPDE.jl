using Test, Random, Statistics
using Lux, ModelingToolkit, NeuralPDE
using ADTypes: AutoForwardDiff
using DomainSets: Interval
using OptimizationOptimJL: BFGS
using StableRNGs: StableRNG

@testset "Itô drift for a finite Wiener expansion" begin
    α, β = 1.2, 1.1
    ω(k) = (k - 0.5) * π
    @parameters t z1 z2
    @variables u(..)
    Dt = Differential(t)
    # The trial function is positive, so scaling the residual by u is valid
    # and keeps the optimizer from reducing the loss by collapsing u to zero.
    eq = Dt(u(t, z1, z2)) / u(t, z1, z2) ~ (α - β^2 / 2) +
        β * √2 * (z1 * cos(ω(1) * t) + z2 * cos(ω(2) * t))
    bcs = [u(0, z1, z2) ~ 1.0]

    rng = StableRNG(566)
    coefficients = randn(rng, 2, 32)
    @test any(z -> z[1] * z[2] < 0, eachcol(coefficients))

    domains = [t ∈ Interval(0.0, 1.0), z1 ∈ Interval(-4.0, 4.0), z2 ∈ Interval(-4.0, 4.0)]
    @test maximum(abs, coefficients) < 4

    # The integrated basis makes the initial condition exact. Fit every coefficient
    # in the exponent, including the drift, from the differential equation.
    function features(x)
        time = x[1:1, :]
        return vcat(time, x[2:2, :] .* sin.(ω(1) .* time), x[3:3, :] .* sin.(ω(2) .* time))
    end
    chain = Chain(WrappedFunction(features), Dense(3 => 1, exp; use_bias = false)) |> f64
    init_params = f64(Lux.initialparameters(rng, chain))
    discretization = PhysicsInformedNN(
        chain, GridTraining([0.25, 1.0, 1.0]); init_params, rng, eval_points = 5
    )
    dependent_variable = u(t, z1, z2)
    @named system = PDESystem(eq, bcs, domains, [t, z1, z2], [dependent_variable])
    problem = discretize(system, discretization; adtype = AutoForwardDiff())
    result = solve(problem, BFGS(); maxiters = 100)
    predict(time, z) = result(time, z[1], z[2]; dv = dependent_variable)

    @test predict(1.0, (0.0, 0.0)) ≈ 1.81303094 rtol = 1.0e-3
    W_kkl(t, z) = √2 * sum(z[k] * sin(ω(k) * t) / ω(k) for k in eachindex(z))
    truncated_sol(t, z) = exp((α - β^2 / 2) * t + β * W_kkl(t, z))
    for time in (0.4, 1.0)
        expected = [truncated_sol(time, z) for z in eachcol(coefficients)]
        predicted = [predict(time, z) for z in eachcol(coefficients)]
        @test all(isapprox.(predicted, expected; rtol = 1.0e-3))
        @test mean(predicted) ≈ mean(expected) rtol = 1.0e-3
        @test var(predicted) ≈ var(expected) rtol = 2.0e-3
    end

    # At t = 1, each sine has magnitude one. The finite expansion is Gaussian
    # with variance given by the sum of its retained mode variances.
    function moments(modes)
        log_variance = 2β^2 * sum(inv(ω(k)^2) for k in 1:modes)
        finite_mean = exp(α - β^2 / 2 + log_variance / 2)
        return finite_mean, finite_mean^2 * expm1(log_variance)
    end
    ito_mean, ito_variance = exp(α), exp(2α) * expm1(β^2)
    mean_2, variance_2 = moments(2)
    mean_256, variance_256 = moments(256)
    @test mean_2 < mean_256 < ito_mean
    @test variance_2 < variance_256 < ito_variance
    @test mean_256 ≈ ito_mean rtol = 5.0e-3
    @test variance_256 ≈ ito_variance rtol = 5.0e-3
end
