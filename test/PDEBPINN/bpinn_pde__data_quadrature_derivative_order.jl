using ModelingToolkit, NeuralPDE, SciMLBase
using Test

@testset "BPINN PDE data quadrature: derivative order" begin
    using Lux, Distributions, AdvancedHMC, LogDensityProblems, MCMCChains,
        ComponentArrays, ForwardDiff, Random, SymbolicUtils
    using SymbolicIndexingInterface: observed, symbolic_container
    using LinearAlgebra: I, norm
    import DomainSets: Interval

    ext = Base.get_extension(NeuralPDE, :NeuralPDEBPINNExt)

    @parameters x t
    @variables u(..)
    Dx = Differential(x)
    Dt = Differential(t)

    # Symbolics 7 fuses Differential(x)^n into one Differential(x, n) node that
    # carries an `order`; mixed partials stay nested. Both must be accumulated.
    _, orders_fused = ext._diff_spec((Dx^4)(u(x, t)))
    @test orders_fused[Symbolics.unwrap(x)] == 4
    _, orders_mixed = ext._diff_spec(Dx(Dt(u(x, t))))
    @test orders_mixed == Dict{Any, Int}(Symbolics.unwrap(x) => 1, Symbolics.unwrap(t) => 1)
    _, orders_nested = ext._diff_spec(Dx(Dt((Dx^2)(u(x, t)))))
    @test orders_nested == Dict{Any, Int}(Symbolics.unwrap(x) => 3, Symbolics.unwrap(t) => 1)

    # The data-quadrature likelihood at the dataset points, compared against
    # hand-written ForwardDiff references of the same masked residuals.
    # rtol = 1e-4 allows O(ε²) truncation and cancellation for ε = 1e-3.
    function quadrature_likelihood(
            sys, disc, Dict_differentials, dataset, chain, θ, phynewstd
        )
        prob = SciMLBase.discretize(sys, disc.pinn)
        md = NeuralPDE.pinn_metadata(prob)
        nets = NeuralPDE.unique_networks(md.networks)
        network_fns = [
            (X, θi) -> ModelingToolkit.getdefault(net.NN)(X, θi)
                for net in nets
        ]
        net_lengths = [length(ModelingToolkit.getdefault(net.θ)) for net in nets]
        L2 = ext.build_data_quadrature(
            sys, Dict_differentials, dataset, network_fns, net_lengths, md
        )
        return L2(θ, [phynewstd])
    end

    function nn_of(chain, θnn)
        ps0, st = Lux.setup(Random.default_rng(), chain)
        ax = getaxes(ComponentArray(ps0))
        return X -> only(first(chain(X, ComponentArray(θnn, ax), st)))
    end

    @testset "Masked derivative coordinates" begin
        data = [0.0 0.5 0.2; 0.0 0.8 0.3]
        dataset = [data]
        chain = Lux.Chain(Lux.Dense(2, 1, abs2; use_bias = false))
        disc = BayesianPINN(
            chain, GridTraining(0.5); dataset = [dataset, nothing], rng = Random.Xoshiro(6)
        )
        θ = [0.5, 0.25]
        σ = 0.3
        for (term, residual) in (
                (Dt(u(0.0, t)), (a, b, x, t) -> 2b^2 * t),
                (Dt(u(t, x)), (a, b, x, t) -> 2a * (a * t + b * x)),
            )
            @named sys = PDESystem(
                term ~ 0.0, [u(x, 0.0) ~ 0.0],
                [x ∈ Interval(0.0, 1.0), t ∈ Interval(0.0, 1.0)], [x, t], [u(x, t)]
            )
            D = Dict(term => Symbolics.variable(:diff_1))
            quadrature(θ) = quadrature_likelihood(sys, disc, D, dataset, chain, θ, σ)
            reference(θ) = sum(
                logpdf(Normal(0, σ), residual(θ..., x, t)) for (_, x, t) in eachrow(data)
            )
            @test quadrature(θ) ≈ reference(θ) atol = 1.0e-10 rtol = 0
            @test ForwardDiff.gradient(quadrature, θ) ≈ ForwardDiff.gradient(reference, θ) atol = 1.0e-10 rtol = 0
        end
    end

    @testset "forcing = $forcing" for forcing in (zero, cos)
        @parameters t p
        @variables u(..)
        Dtt = Differential(t)^2
        eq = Dtt(u(t)) ~ -p * u(t) + forcing(t)
        bcs = [u(0.0) ~ 0.0, Differential(t)(u(0.0)) ~ 1.0]
        @named sys = PDESystem(
            eq, bcs, [t ∈ Interval(0.0, 1.0)], [t], [u(t)], [p];
            initial_conditions = Dict(p => 1.0)
        )
        tdata = [0.1, 0.4, 0.7, 0.95]
        ydata = sin.(tdata)
        dataset = [hcat(ydata, tdata)]
        D = Dict(Dtt(u(t)) => Symbolics.variable(:diff_1))
        chain = Lux.Chain(Lux.Dense(1, 4, Lux.tanh), Lux.Dense(4, 1))
        disc = BayesianPINN(
            [chain], GridTraining([0.25]); param_estim = true,
            dataset = [dataset, nothing], rng = Random.Xoshiro(3)
        )
        θ = collect(SciMLBase.discretize(sys, disc.pinn).u0)
        phynewstd = 0.35
        code_dq = quadrature_likelihood(sys, disc, D, dataset, chain, θ, phynewstd)
        θnn = θ[1:(end - 1)]
        pp = θ[end]
        nn = nn_of(chain, θnn)
        hand = sum(
            logpdf(
                Normal(0, phynewstd),
                ForwardDiff.derivative(
                    s -> ForwardDiff.derivative(z -> nn([z]), s), xi
                ) + pp * yi - forcing(xi)
            )
                for (xi, yi) in zip(tdata, ydata)
        )
        @test code_dq ≈ hand rtol = 1.0e-4
    end

    let
        @parameters x t p
        @variables u(..)
        Dx = Differential(x)
        Dt = Differential(t)
        eq = Dx(Dt(u(x, t))) ~ -p * u(x, t)
        bcs = [u(x, 0.0) ~ 0.0]
        @named sys = PDESystem(
            eq, bcs, [x ∈ Interval(0.0, 1.0), t ∈ Interval(0.0, 1.0)],
            [x, t], [u(x, t)], [p]; initial_conditions = Dict(p => 1.0)
        )
        pts = [(0.2, 0.1), (0.5, 0.4), (0.8, 0.9)]
        ydata = [sin(xi + ti) for (xi, ti) in pts]
        dataset = [hcat(ydata, [xi for (xi, ti) in pts], [ti for (xi, ti) in pts])]
        D = Dict(Dx(Dt(u(x, t))) => Symbolics.variable(:diff_1))
        chain = Lux.Chain(Lux.Dense(2, 4, Lux.tanh), Lux.Dense(4, 1))
        disc = BayesianPINN(
            [chain], GridTraining([0.25, 0.25]); param_estim = true,
            dataset = [dataset, nothing], rng = Random.Xoshiro(4)
        )
        θ = collect(SciMLBase.discretize(sys, disc.pinn).u0)
        phynewstd = 0.3
        code_dq = quadrature_likelihood(sys, disc, D, dataset, chain, θ, phynewstd)
        θnn = θ[1:(end - 1)]
        pp = θ[end]
        nn = nn_of(chain, θnn)
        hand = sum(
            logpdf(
                Normal(0, phynewstd),
                ForwardDiff.derivative(
                    xv -> ForwardDiff.derivative(tv -> nn([xv, tv]), ti), xi
                ) + pp * yi
            )
                for ((xi, ti), yi) in zip(pts, ydata)
        )
        @test code_dq ≈ hand rtol = 1.0e-4
    end

    # Fused mixed partial: Dx^2(Dt(u)) = -p u (order 2 in x, 1 in t).
    let
        @parameters x t p
        @variables u(..)
        Dx = Differential(x)
        Dt = Differential(t)
        eq = (Dx^2)(Dt(u(x, t))) ~ -p * u(x, t)
        bcs = [u(x, 0.0) ~ 0.0]
        @named sys = PDESystem(
            eq, bcs, [x ∈ Interval(0.0, 1.0), t ∈ Interval(0.0, 1.0)],
            [x, t], [u(x, t)], [p]; initial_conditions = Dict(p => 1.0)
        )
        pts = [(0.2, 0.1), (0.5, 0.4), (0.8, 0.9)]
        ydata = [cos(xi * ti) for (xi, ti) in pts]
        dataset = [hcat(ydata, [xi for (xi, ti) in pts], [ti for (xi, ti) in pts])]
        D = Dict((Dx^2)(Dt(u(x, t))) => Symbolics.variable(:diff_1))
        chain = Lux.Chain(Lux.Dense(2, 4, Lux.tanh), Lux.Dense(4, 1))
        disc = BayesianPINN(
            [chain], GridTraining([0.25, 0.25]); param_estim = true,
            dataset = [dataset, nothing], rng = Random.Xoshiro(5)
        )
        θ = collect(SciMLBase.discretize(sys, disc.pinn).u0)
        phynewstd = 0.3
        code_dq = quadrature_likelihood(sys, disc, D, dataset, chain, θ, phynewstd)
        θnn = θ[1:(end - 1)]
        pp = θ[end]
        nn = nn_of(chain, θnn)
        hand = sum(
            logpdf(
                Normal(0, phynewstd),
                ForwardDiff.derivative(
                    x1 ->
                    ForwardDiff.derivative(
                        x2 -> ForwardDiff.derivative(tv -> nn([x2, tv]), ti),
                        x1
                    ),
                    xi
                ) + pp * yi
            )
                for ((xi, ti), yi) in zip(pts, ydata)
        )
        @test code_dq ≈ hand rtol = 1.0e-4
    end

    # Coordinate AD must score an exact high-frequency manufactured solution
    # exactly: a fixed finite-difference step of 1e-3 cannot resolve
    # cos(1000x) and returns a large spurious weight gradient here.
    @testset "Fourth derivative at an exact solution" begin
        @parameters x
        @variables u(..)
        Dx = Differential(x)
        @named sys = PDESystem(
            (Dx^4)(u(x)) ~ cos(1000.0 * x), [u(0.0) ~ 1.0e-12],
            [x ∈ Interval(0.0, 1.0)], [x], [u(x)]
        )
        disc = PhysicsInformedNN(
            Lux.Chain(Lux.Dense(1, 1)), GridTraining(0.25); rng = Random.Xoshiro(1)
        )
        md = NeuralPDE.pinn_metadata(SciMLBase.discretize(sys, disc))
        # Trial field θ*cos(1000x): its fourth derivative is θ*1e12*cos(1000x),
        # so θ = 1e-12 solves the equation exactly.
        network_fns = [(X, θ) -> reshape(θ[1] .* cos.(1000.0 .* vec(X[1, :])), 1, :)]
        ll = ext.build_physics_at_points(
            sys, [[0.0 0.0]], nothing, network_fns, [1], md, [0.05], [0.05]
        )
        reference(θ) = logpdf(Normal(0, 0.05), θ[1] * 1.0e12 - 1.0)
        for θ in ([1.0e-12], [2.0e-12])
            @test ll(θ) ≈ reference(θ) rtol = 1.0e-8
            @test ForwardDiff.gradient(ll, θ) ≈ ForwardDiff.gradient(reference, θ) rtol = 1.0e-6
        end
        @test ll([1.0e-12]) ≈ logpdf(Normal(0, 0.05), 0.0) rtol = 1.0e-10
        @test ForwardDiff.gradient(ll, [1.0e-12]) ≈ [0.0] atol = 1.0e-6
    end

    # A unit slope far from the origin: a fixed 1e-3 stencil step is below
    # the spacing of Float64 at 1e14, so finite differences see no change.
    @testset "Translated linear field at a large coordinate" begin
        @parameters x
        @variables u(..)
        Dx = Differential(x)
        @named sys = PDESystem(
            Dx(u(x)) ~ 1.0, [u(0.0) ~ 0.0],
            [x ∈ Interval(0.0, 1.0)], [x], [u(x)]
        )
        disc = PhysicsInformedNN(
            Lux.Chain(Lux.Dense(1, 1)), GridTraining(0.25); rng = Random.Xoshiro(1)
        )
        md = NeuralPDE.pinn_metadata(SciMLBase.discretize(sys, disc))
        network_fns = [(X, θ) -> reshape(θ[1] .* vec(X[1, :]), 1, :)]
        ll = ext.build_physics_at_points(
            sys, [[0.0 1.0e14]], nothing, network_fns, [1], md, [0.05], [0.05]
        )
        reference(θ) = logpdf(Normal(0, 0.05), θ[1] - 1.0)
        for θ in ([1.0], [2.0])
            @test ll(θ) ≈ reference(θ) rtol = 1.0e-10
            @test ForwardDiff.gradient(ll, θ) ≈ ForwardDiff.gradient(reference, θ) rtol = 1.0e-10
        end
    end

    @testset "Masked residual with two calls to one variable" begin
        @parameters x
        @variables u(..)
        Dx = Differential(x)
        @named sys = PDESystem(
            Dx(u(x)) + u(x) - u(0.0) ~ 0.0, [u(0.0) ~ 2.0],
            [x ∈ Interval(0.0, 1.0)], [x], [u(x)]
        )
        disc = PhysicsInformedNN(
            Lux.Chain(Lux.Dense(1, 1)), GridTraining(0.25); rng = Random.Xoshiro(1)
        )
        md = NeuralPDE.pinn_metadata(SciMLBase.discretize(sys, disc))
        # Trial field u(x) = θ + x: Dx(u) = 1 and u(0) = θ from the network,
        # while the canonical u(x) is pinned to the observations 2 + x, so
        # the masked residual at θ = 2 is 1 + x.
        network_fns = [(X, θ) -> reshape(θ[1] .+ vec(X[1, :]), 1, :)]
        xs = [0.2, 0.7]
        dataset = [hcat(2.0 .+ xs, xs)]
        D = Dict(Dx(u(x)) => Symbolics.variable(:diff_1))
        quad = ext.build_data_quadrature(sys, D, dataset, network_fns, [1], md)
        reference(θ) = sum(logpdf(Normal(0, 0.3), 1.0 + (2.0 + x) - θ[1]) for x in xs)
        θ = [2.0]
        @test quad(θ, [0.3]) ≈ reference(θ) rtol = 1.0e-10
        @test quad(θ, [0.3]) ≈ sum(logpdf(Normal(0, 0.3), 1.0 + x) for x in xs) rtol = 1.0e-10
        @test ForwardDiff.gradient(θv -> quad(θv, [0.3]), θ) ≈
            ForwardDiff.gradient(reference, θ) rtol = 1.0e-10
    end

    # The masked term's contribution to the full sampled density (and its
    # parameter gradient) must equal an independently computed, nonzero
    # masked Gaussian — not merely change the density somehow.
    @testset "Masked contribution to the full target density" begin
        @parameters t p
        @variables u(..)
        Dtt = Differential(t)^2
        eq = Dtt(u(t)) ~ -p * u(t)
        bcs = [u(0.0) ~ 0.0, Differential(t)(u(0.0)) ~ 1.0]
        @named sys = PDESystem(
            eq, bcs, [t ∈ Interval(0.0, 1.0)], [t], [u(t)], [p];
            initial_conditions = Dict(p => 1.0)
        )
        tdata = [0.1, 0.4, 0.7, 0.95]
        ydata = sin.(tdata)
        dataset = [hcat(ydata, tdata)]
        D = Dict(Dtt(u(t)) => Symbolics.variable(:diff_1))
        chain = Lux.Chain(Lux.Dense(1, 4, Lux.tanh), Lux.Dense(4, 1))
        disc = BayesianPINN(
            [chain], GridTraining([0.25]); param_estim = true,
            dataset = [dataset, nothing], rng = Random.Xoshiro(3)
        )
        prob = SciMLBase.discretize(sys, disc.pinn)
        md = NeuralPDE.pinn_metadata(prob)
        nets = NeuralPDE.unique_networks(md.networks)
        network_fns = [
            (X, θi) -> ModelingToolkit.getdefault(net.NN)(X, θi)
                for net in nets
        ]
        net_lengths = [length(ModelingToolkit.getdefault(net.θ)) for net in nets]
        θ = collect(prob.u0)
        σ = 0.35
        stds = ext._block_stds(md.blocks, [0.3], [0.4, 0.4])
        fns = [observed(symbolic_container(prob), b.residual) for b in md.blocks]
        priors = Distributions.Distribution[
            MvNormal(zeros(sum(net_lengths)), I), Normal(1.0, 1.0),
        ]
        make_target(L2) = ext.PDELogTargetDensity(
            length(θ), prob, fns, stds, priors, 1, nothing, Float64[],
            network_fns, net_lengths, [σ], nothing, L2
        )
        unmasked = make_target(nothing)
        masked = make_target(
            ext.build_data_quadrature(sys, D, dataset, network_fns, net_lengths, md)
        )
        density(target, θv) = LogDensityProblems.logdensity(target, θv)
        function masked_reference(θv)
            nn = nn_of(chain, θv[1:(end - 1)])
            return sum(
                logpdf(
                    Normal(0, σ),
                    ForwardDiff.derivative(
                        s -> ForwardDiff.derivative(z -> nn([z]), s), xi
                    ) + θv[end] * yi
                )
                    for (xi, yi) in zip(tdata, ydata)
            )
        end
        @test abs(masked_reference(θ)) > 1.0e-6
        @test norm(ForwardDiff.gradient(masked_reference, θ)) > 1.0e-6
        @test density(masked, θ) - density(unmasked, θ) ≈ masked_reference(θ) rtol = 1.0e-8
        @test ForwardDiff.gradient(θv -> density(masked, θv), θ) -
            ForwardDiff.gradient(θv -> density(unmasked, θv), θ) ≈
            ForwardDiff.gradient(masked_reference, θ) rtol = 1.0e-6
    end
end
