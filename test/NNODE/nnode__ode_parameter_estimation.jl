using ModelingToolkit, NeuralPDE, SciMLBase
using Test

@testset "ODE Parameter Estimation" begin
    using OrdinaryDiffEq, Random, Lux, OptimizationOptimJL, LineSearches
    using Optim: BFGS
    Random.seed!(100)

    function lorenz(u, p, t)
        return [
            p[1] * (u[2] - u[1]),
            u[1] * (p[2] - u[3]) - u[2],
            u[1] * u[2] - p[3] * u[3],
        ]
    end
    tspan = (0.0, 1.0)
    prob = ODEProblem(lorenz, [1.0, 0.0, 0.0], tspan, [1.0, 1.0, 1.0])
    true_p = [2.0, 3.0, 2.0]
    prob2 = remake(prob, p = true_p)
    n = 8
    luxchain = Chain(Dense(1, n, σ), Dense(n, n, σ), Dense(n, 3))
    sol = solve(prob2, Tsit5(); saveat = 0.01)
    t_ = sol.t
    u_ = sol.u
    sol_points = hcat(u_...)
    u1_ = [u_[i][1] for i in eachindex(t_)]
    u2_ = [u_[i][2] for i in eachindex(t_)]
    u3_ = [u_[i][3] for i in eachindex(t_)]
    dataset = [u1_, u2_, u3_, t_, ones(length(t_))]

    alg = NNODE(
        luxchain, BFGS(linesearch = BackTracking());
        strategy = GridTraining(0.01), dataset = dataset,
        param_estim = true
    )

    sol = solve(prob, alg; verbose = false, abstol = 1.0e-8, maxiters = 1000, saveat = t_)

    @test sol.k.u.p ≈ true_p atol = 1.0e-2
    @test reduce(hcat, sol.u) ≈ sol_points atol = 1.0e-2
end

@testset "NNODE parameter containers" begin
    using Random, Lux, OptimizationOptimJL, LineSearches
    using Optim: BFGS

    luxchain = Chain(Dense(1, 1))
    init_params, _ = Lux.setup(MersenneTwister(100), luxchain)
    alg = NNODE(
        luxchain, BFGS(linesearch = BackTracking()), init_params;
        strategy = GridTraining(0.25), dataset = [[0.0, 2.0], [0.0, 1.0], [1.0, 1.0]],
        param_estim = true
    )

    @testset "$kind" for (kind, p, rate) in (
            ("scalar", 1.0, identity),
            ("numeric vector", [1.0], only),
            ("named tuple", (rate = 1.0,), p -> p.rate),
        )
        prob = ODEProblem((u, p, t) -> rate(p), 0.0, (0.0, 1.0), p)
        sol = solve(prob, alg; verbose = false, abstol = 1.0e-12, maxiters = 100, saveat = [0.0, 1.0])
        @test rate(sol.k.u.p) ≈ 2.0 atol = 1.0e-5
    end

    prob = ODEProblem((u, p, t) -> only(p), 0.0, (0.0, 1.0), (1.0,))
    @test_throws ArgumentError(
        "NNODE received tuple parameters for parameter estimation. " *
            "Pass a numeric vector such as [a, b] as the ODEProblem parameters."
    ) solve(prob, alg; verbose = false, maxiters = 1)
end

@testset "NNODE ModelingToolkit parameter estimation" begin
    using Random, Lux, OptimizationOptimJL, LineSearches
    using Optim: BFGS
    using ModelingToolkit: t_nounits as t, D_nounits as D

    @variables y(t)
    @parameters rate fixed_gain [tunable = false]
    @mtkcompile sys = System([D(y) ~ rate * fixed_gain], t)
    prob = ODEProblem{false}(sys, [y => 0.0, rate => 0.5, fixed_gain => 2.0], (0.0, 1.0))

    ts = 0.0:0.25:1.0
    data = 3 .* ts
    additional_loss(phi, θ) = sum(abs2, vec(phi(ts, θ)) .- data)
    chain = Chain(Dense(1, 1))
    ps, _ = Lux.setup(MersenneTwister(100), chain) |> f64
    opt = BFGS(linesearch = BackTracking())

    @testset "$strategy" for strategy in (GridTraining(0.25), nothing, QuadratureTraining())
        alg = NNODE(chain, opt, ps; strategy, param_estim = true, additional_loss)
        sol = solve(prob, alg; abstol = 1.0e-12, maxiters = 100, saveat = ts, tstops = ts)
        @test only(sol.k.u.p) ≈ 1.5 atol = 1.0e-5
        @test only(sol.u[end]) ≈ 3.0 atol = 1.0e-5
        @test prob.ps[rate] == 0.5
        @test prob.ps[fixed_gain] == 2.0
    end
end
