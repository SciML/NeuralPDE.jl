using ADTypes: AutoForwardDiff
using DomainSets: Interval
using Integrals: GaussLegendre
using LineSearches: BackTracking
using Lux: Chain, Dense
using ModelingToolkitBase: PDESystem, @named, @parameters
using NeuralPDE: PhysicsInformedNN, StochasticTraining, QuasiRandomTraining,
    GridTraining, QuadratureTraining, PINNSamplingCallbackCtx, discretize, pinn_metadata, resample!
using Optimization: OptimizationCache
using OptimizationIpopt: IpoptOptimizer
using OptimizationOptimJL: BFGS, LBFGS
using OptimizationOptimisers: Adam
using Random: Xoshiro, seed!
using SciMLBase: SciMLBase, OptimizationProblem, init, reinit!, remake, solve, solve!
using Statistics: mean
using SymbolicIndexingInterface: getp
using SymbolicUtils: getmetadata
using Symbolics: @variables, Differential
using Test

struct FixedCollocationOptimizer end
SciMLBase.allowscallback(::FixedCollocationOptimizer) = false
function SciMLBase.__init(prob::OptimizationProblem, opt::FixedCollocationOptimizer; kwargs...)
    @test !haskey(kwargs, :callback)
    return OptimizationCache(prob, opt; kwargs...)
end
function SciMLBase.__init(prob::OptimizationProblem, opt::FixedCollocationOptimizer, local_opt; maxiters = 2)
    @test local_opt === Adam(0.025)
    return OptimizationCache(prob, opt; maxiters)
end
function SciMLBase.__solve(prob::OptimizationProblem, opt::FixedCollocationOptimizer; kwargs...)
    return solve!(SciMLBase.__init(prob, opt; kwargs...))
end
function SciMLBase.__solve(prob::OptimizationProblem, opt::FixedCollocationOptimizer, local_opt; kwargs...)
    return solve!(SciMLBase.__init(prob, opt, local_opt; kwargs...))
end
function SciMLBase.__solve(cache::OptimizationCache{FixedCollocationOptimizer})
    return SciMLBase.build_solution(cache, cache.opt, cache.u0, cache.f(cache.u0, cache.p))
end

struct NestedCollocationOptimizer end
function SciMLBase.__solve(prob::OptimizationProblem, ::NestedCollocationOptimizer; kwargs...)
    return solve(prob, Adam(0.01); wrap = Val(false), kwargs...)
end

@testset "Automatic PINN collocation resampling" begin
    @parameters x
    @variables u(..)
    @named sys = PDESystem(
        Differential(x)(u(x)) ~ x, [u(0.0) ~ 0.0],
        [x ∈ Interval(0.0, 1.0)], [x], [u(x)]
    )
    function problem(strategy; problem_options = (;), rng = Xoshiro(1), kwargs...)
        disc = PhysicsInformedNN(Chain(Dense(1, 1)), strategy; rng, kwargs...)
        return discretize(sys, disc; adtype = AutoForwardDiff(), problem_options...)
    end
    get_points(prob) = getp(prob, first(pinn_metadata(prob).blocks).xs)
    sampling_callback(prob) = getmetadata(prob.f.sys, PINNSamplingCallbackCtx, nothing)

    @testset "$strategy" for (strategy, redraw) in (
            (StochasticTraining(8), true),
            (QuasiRandomTraining(8), true),
            (QuasiRandomTraining(8; resampling = false), false),
            (GridTraining(0.125), false),
            (QuadratureTraining(; quadrature_alg = GaussLegendre(n = 8)), false),
        )
        prob = problem(strategy)
        @test (sampling_callback(prob) !== nothing) == redraw
        @test !haskey(prob.kwargs, :callback)
        points = get_points(prob)
        initial = copy(points(prob))
        solve(prob, Adam(0.01); maxiters = 2, save_best = false)
        @test (points(prob) != initial) == redraw
    end

    @testset "Discretizer opt-out for $strategy" for strategy in (
            StochasticTraining(8), QuasiRandomTraining(8),
        )
        prob = problem(strategy; resampling = false)
        @test sampling_callback(prob) === nothing
        points = get_points(prob)
        initial = copy(points(prob))
        solve(prob, Adam(0.01); maxiters = 2, save_best = false)
        @test points(prob) == initial

        remade = remake(prob)
        solve(remade, NestedCollocationOptimizer(); maxiters = 2, save_best = false)
        @test points(remade) == initial

        resample!(prob)
        @test points(prob) != initial
    end

    @testset "Manual callback schedule" begin
        prob = problem(StochasticTraining(8); resampling = false)
        points = get_points(prob)
        initial = copy(points(prob))
        batches = Matrix{Float64}[]
        record_batch = function (state, loss)
            push!(batches, copy(points(state.p)))
            state.iter == 2 && resample!(state.p, pinn_metadata(prob))
            return false
        end
        solve(prob, Adam(0.01); maxiters = 3, save_best = false, callback = record_batch)
        @test length(batches) == 3
        @test batches[1] == batches[2] == initial
        @test points(prob) == batches[3] != initial
    end

    @testset "Callback supplied by the discretizer" begin
        calls = Ref(0)
        callback = (state, loss) -> (calls[] += 1; false)
        prob = problem(StochasticTraining(8); problem_options = (; callback))
        points = get_points(prob)
        initial = copy(points(prob))
        @test sampling_callback(prob) !== nothing
        @test prob.kwargs[:callback] === callback
        @test prob.f(prob.u0, prob.p) == prob.f(prob.u0, prob.p)
        @test points(prob) == initial

        solve!(init(prob, Adam(0.01); maxiters = 2, save_best = false))
        @test calls[] == 2
        @test points(prob) == initial

        solve(prob, BFGS(linesearch = BackTracking()); maxiters = 10)
        @test calls[] > 2
        @test points(prob) == initial

        calls[] = 0
        solve(prob, Adam(0.01); maxiters = 2, save_best = false)
        @test calls[] == 2
        @test points(prob) != initial
    end

    # A user callback observes the batch used to evaluate its loss and can stop the solve.
    prob = problem(StochasticTraining(8))
    points = get_points(prob)
    initial = copy(points(prob))
    seen = Matrix{Float64}[]
    callback = (state, loss) -> (push!(seen, copy(points(state.p))); length(seen) == 2)
    ret = solve(prob; alg = Adam(0.01), maxiters = 5, save_best = false, callback, wrap = Val(false))
    @test ret isa SciMLBase.AbstractOptimizationSolution
    @test length(seen) == 2
    @test first(seen) == initial
    @test seen[2] != initial
    @test points(prob) == seen[2]

    calls = Ref(0)
    stored = remake(problem(StochasticTraining(8)); callback = (state, loss) -> (calls[] += 1; true))
    initial = copy(get_points(stored)(stored))
    solve(stored, NestedCollocationOptimizer(); maxiters = 5, save_best = false)
    @test calls[] == 1
    @test get_points(stored)(stored) == initial

    @testset "Callback-free optimizer" for strategy in (GridTraining(0.25), StochasticTraining(8))
        prob = problem(strategy)
        points = get_points(prob)
        before = copy(points(prob))
        solve(prob, FixedCollocationOptimizer(); wrap = Val(false))
        solve!(init(prob, FixedCollocationOptimizer()))
        outer, local_opt = FixedCollocationOptimizer(), Adam(0.025)
        expected = prob.f(prob.u0, prob.p)
        @test solve(prob, outer, local_opt; wrap = Val(false)).objective ≈ expected
        @test solve!(init(prob, outer, local_opt)).objective ≈ expected
        @test points(prob) == before
    end

    @testset "Fixed-batch optimum for $opt" for opt in (
            BFGS(linesearch = BackTracking()), LBFGS(linesearch = BackTracking()),
        )
        prob = problem(StochasticTraining(8))
        points = get_points(prob)
        before = copy(points(prob))
        sol = solve(prob, opt; wrap = Val(false), maxiters = 10)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [mean(before), 0.0] atol = 1.0e-8
        @test points(prob) == before
    end

    @testset "Adam best-iterate replay" begin
        prob = problem(StochasticTraining(8); rng = Xoshiro(11))
        points = get_points(prob)
        batches = Matrix{Float64}[]
        iterations = Int[]
        losses = Float64[]
        objective(u, X) = mean(abs2, u[1] .- X) + abs2(u[2])
        record_replay = function (state, loss)
            X = points(state.p)
            w, b = state.u
            @test loss ≈ objective(state.u, X) atol = 1.0e-9
            @test state.grad ≈ [2 * (w - mean(X)), 2b] atol = 1.0e-9
            push!(batches, copy(X))
            push!(iterations, state.iter)
            push!(losses, loss)
            return false
        end
        sol = solve(prob, Adam(0.01); maxiters = 2, callback = record_replay, wrap = Val(false))
        @test iterations == [1, 2, 2]
        @test losses[1] < losses[2]
        @test batches[2] != batches[1]
        @test batches[end] == batches[1]
        @test points(prob) == batches[end]
        @test sol.objective ≈ objective(sol.u, points(prob)) atol = 1.0e-9
    end

    @named nonlinear = PDESystem(
        Differential(x)(u(x)) + sqrt(u(x)) ~ 1.5, [u(0.0) ~ 0.0],
        [x ∈ Interval(0.0, 1.0)], [x], [u(x)]
    )
    function nonlinear_problem(seed)
        disc = PhysicsInformedNN(
            Chain(Dense(1, 1)), StochasticTraining(8);
            init_params = [1.0, 0.01], rng = Xoshiro(1)
        )
        prob = discretize(nonlinear, disc; adtype = AutoForwardDiff())
        seed!(pinn_metadata(prob).disc.rng, seed)
        resample!(prob)
        return prob
    end
    nonlinear_loss(w, b, X) = mean(abs2, w .+ sqrt.(w .* X .+ b) .- 1.5) + abs2(b)

    @testset "Restore winning batch before replay differentiation" for replace in (false, true)
        prob = nonlinear_problem(261)
        points = get_points(prob)
        initial = copy(points(prob))
        p = replace ? deepcopy(prob.p) : prob.p
        batches = Matrix{Float64}[]
        iterations = Int[]
        record_batches = function (state, loss)
            push!(batches, copy(points(state.p)))
            push!(iterations, state.iter)
            return false
        end
        opt = Adam(0.05)
        sol = if replace
            solve(prob, opt; p, maxiters = 3, callback = record_batches, wrap = Val(false))
        else
            solve(prob, opt; maxiters = 3, callback = record_batches, wrap = Val(false))
        end
        @test iterations == [1, 2, 3, 3]
        @test batches[2] != batches[3]
        @test points(p) == batches[end] == batches[2]
        @test points(prob) == (replace ? initial : batches[2])
        w, b = sol.u
        @test minimum(w .* batches[3] .+ b) < 0
        @test sol.objective ≈ nonlinear_loss(w, b, points(p))
    end

    @testset "Cache reinitialization" begin
        prob = problem(StochasticTraining(8))
        points = get_points(prob)
        before = copy(points(prob))
        active = deepcopy(prob.p)
        resample!(active, pinn_metadata(prob); rng = Xoshiro(42))
        active_before = copy(points(active))
        @test active_before != before

        # Ipopt's callback state does not expose its parameter container.
        cache = init(prob, IpoptOptimizer(); maxiters = 20, verbose = 0)
        reinit!(cache; p = active)
        sol = solve!(cache)
        @test SciMLBase.successful_retcode(sol)
        @test points(active) == active_before
        @test points(prob) == before
    end

    @testset "Fixed-batch Adam replay after cache reinitialization" begin
        prob = nonlinear_problem(12)
        points = get_points(prob)
        before = copy(points(prob))
        active = deepcopy(prob.p)
        opt = Adam(0.05)
        iterations = Int[]
        record_reinitialized = function (state, loss)
            push!(iterations, state.iter)
            @test points(state.p) == before
            @test loss ≈ nonlinear_loss(state.u..., before)
            return false
        end
        cache = init(prob, opt; maxiters = 4, callback = record_reinitialized)
        reinit!(cache; p = active)
        sol = solve!(cache)
        expected = solve!(init(nonlinear_problem(12), opt; maxiters = 4))
        @test iterations == [1, 2, 3, 4, 4]
        @test points(active) == points(prob) == before
        @test sol.u ≈ expected.u
        @test sol.objective ≈ nonlinear_loss(sol.u..., before)
    end

    @testset "Adam replay gradient after cache reinitialization" begin
        prob = problem(StochasticTraining(8))
        points = get_points(prob)
        before = copy(points(prob))
        active = deepcopy(prob.p)
        calls = Int[]
        check_replay_gradient = function (state, loss)
            if !isempty(calls) && state.iter == last(calls)
                w, b = state.u
                @test state.grad ≈ [2 * (w - mean(points(state.p))), 2b] atol = 1.0e-9
            end
            push!(calls, state.iter)
            return false
        end
        cache = init(prob, Adam(0.01); maxiters = 2, callback = check_replay_gradient)
        reinit!(cache; p = active)
        solve!(cache)
        @test calls == [1, 2, 2]
        @test points(active) == points(prob) == before
    end
end
