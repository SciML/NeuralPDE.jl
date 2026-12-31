using NeuralPDE, Distributions, Test, Zygote

@testset "Scalar initial density away from u0" begin
    # On [-1, 1] this reflected heat mode has unit mass and the right value at
    # u0 = 0 for every amplitude. Only amplitude zero gives the uniform initial law.
    xs = -1.0:0.05:1.0
    t₀ = 0.25
    function density(xt, a)
        x = xt[1:1, :]
        t = xt[2:2, :]
        return @. 0.5 + a * sinpi(x / 2) * exp(-π^2 * (t - t₀) / 8)
    end
    loss = NeuralPDE._sdepinn_initial_loss(Uniform(-1, 1), xs, t₀)
    a = 0.1
    scale = sum(abs2, sinpi.(xs ./ 2)) / length(xs)
    @test loss(density, 0.0) == 0
    @test loss(density, a) ≈ a^2 * scale
    @test only(Zygote.gradient(b -> loss(density, b), a)) ≈ 2a * scale
end

@testset "Scalar initial density with an endpoint singularity" begin
    using Integrals, Lux, OptimizationOptimisers, SciMLBase, StableRNGs
    using OptimizationOptimisers: Adam

    xs = 0.0:0.1:1.0
    t₀ = 0.0
    initial_density = Beta(0.5, 0.5)
    loss = NeuralPDE._sdepinn_initial_loss(initial_density, xs, t₀)
    @test loss !== nothing

    # Both endpoints have an infinite density, so only interior samples enter the
    # profile target and batch.
    target = pdf.(initial_density, xs)
    finite = isfinite.(target)
    @test !all(finite)
    constant_density(xt, c) = fill(c, size(xt, 2))
    @test loss(constant_density, 0.3) ≈ mean(abs2, 0.3 .- target[finite])

    # With no finite sample the profile term falls back to the point constraint.
    @test NeuralPDE._sdepinn_initial_loss(initial_density, [0.0, 1.0], t₀) === nothing

    # Deterministic scalar solve on [0, 1]: zero drift, unit diffusion, u0 = 0.5.
    prob = SDEProblem((u, p, t) -> 0.0, (u, p, t) -> 1.0, 0.5, (0.0, 0.1))
    chain = Lux.Chain(Dense(2, 4, Lux.tanh), Dense(4, 1)) |> f64
    initial_parameters = Lux.initialparameters(StableRNG(7), chain)
    for λ_ic in (1.0, 0.0)
        alg = SDEPINN(
            chain = chain,
            optimalg = Adam(0.01),
            norm_loss_alg = QuadGKJL(),
            initial_parameters = initial_parameters,
            x_0 = 0.0,
            x_end = 1.0,
            dx = 0.1,
            Nt = 2,
            λ_ic = λ_ic,
            distrib = initial_density
        )
        sol, _ = solve(prob, alg, maxiters = 1)
        @test isfinite(sol.objective)
        cache = sol.cache
        @test isfinite(cache.f(cache.u0, cache.p))
        gradient = only(Zygote.gradient(u -> cache.f(u, cache.p), cache.u0))
        @test all(isfinite, gradient)
    end
end
