using ADTypes: AutoForwardDiff
using DomainSets: Interval
using Integrals: GaussLegendre
using Lux: Chain, Dense
using ModelingToolkitBase: PDESystem, @named, @parameters
using NeuralPDE: PhysicsInformedNN, StochasticTraining, QuasiRandomTraining,
    GridTraining, QuadratureTraining, discretize, pinn_metadata
using Optimization: OptimizationCache
using OptimizationOptimisers: Adam
using Random: Xoshiro
using SciMLBase: SciMLBase, OptimizationProblem, init, remake, solve, solve!
using SymbolicIndexingInterface: getp
using Symbolics: @variables, Differential
using Test

struct FixedCollocationOptimizer end
SciMLBase.allowscallback(::FixedCollocationOptimizer) = false
function SciMLBase.__solve(prob::OptimizationProblem, opt::FixedCollocationOptimizer; kwargs...)
    state = OptimizationCache(prob, opt; kwargs...)
    return SciMLBase.build_solution(state, opt, prob.u0, prob.f(prob.u0, prob.p))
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
    function problem(strategy; kwargs...)
        disc = PhysicsInformedNN(Chain(Dense(1, 1)), strategy; rng = Xoshiro(1))
        return discretize(sys, disc; adtype = AutoForwardDiff(), kwargs...)
    end
    get_points(prob) = getp(prob, first(pinn_metadata(prob).blocks).xs)

    @testset "$strategy" for (strategy, redraw) in (
            (StochasticTraining(8), true),
            (QuasiRandomTraining(8), true),
            (QuasiRandomTraining(8; resampling = false), false),
            (GridTraining(0.125), false),
            (QuadratureTraining(; quadrature_alg = GaussLegendre(n = 8)), false),
        )
        prob = problem(strategy)
        points = get_points(prob)
        initial = copy(points(prob))
        solve(prob, Adam(0.01); maxiters = 2, save_best = false)
        @test (points(prob) != initial) == redraw
    end

    prob = problem(StochasticTraining(8))
    points = get_points(prob)
    initial = copy(points(prob))
    solve(prob, Adam(0.01); resampling = false, maxiters = 2, save_best = false)
    @test points(prob) == initial
    solve(prob, FixedCollocationOptimizer(); wrap = Val(false))
    @test points(prob) == initial
    solve(prob, NestedCollocationOptimizer(); resampling = false, maxiters = 2, save_best = false)
    @test points(prob) == initial

    # A user callback observes the batch used to evaluate its loss and can stop the solve.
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

    incremental = problem(StochasticTraining(8))
    points = get_points(incremental)
    initial = copy(points(incremental))
    frozen = init(incremental, Adam(0.01); resampling = false, maxiters = 2, save_best = false)
    solve!(frozen)
    @test points(incremental) == initial
    solve!(init(incremental, Adam(0.01); maxiters = 2, save_best = false))
    @test points(incremental) != initial
end
