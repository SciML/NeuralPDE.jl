using ADTypes: AutoEnzyme
using DomainSets: Interval
using Enzyme: Enzyme
using Lux: Chain, Dense
using NeuralPDE: AdaptiveActivation, Differential, GridTraining, PDESystem, PhysicsInformedNN,
    @named, @parameters, @variables, discretize, solve
using Optimisers: Descent
using Random: Xoshiro
using Test: @test, @testset

@testset "Default Enzyme backend trains the activation multiplier" begin
    @parameters x
    @variables u(..)
    equation = Differential(x)(u(x)) ~ 2.0
    boundaries = [u(0.0) ~ 0.0]
    domains = [x ∈ Interval(0.0, 1.0)]
    @named system = PDESystem(equation, boundaries, domains, [x], [u(x)])

    chain = Chain(
        Dense(1 => 1; use_bias = false, init_weight = (_, dims...) -> fill(3.0, dims)),
        AdaptiveActivation(3, 1 / 3; T = Float64)
    )
    disc = PhysicsInformedNN(chain, GridTraining(0.25); rng = Xoshiro(3))
    prob = discretize(system, disc)
    objective(θ) = prob.f(θ, prob.p)

    # With weight w and multiplier m, u(x) = wmx, the objective is (wm - 2)^2 and
    # the boundary loss is zero. At (w, m) = (3, 1) the gradient is
    # (2m(wm - 2), 2w(wm - 2)) = (2, 6).
    @test prob.f.adtype isa AutoEnzyme
    @test prob.u0 == [3.0, 1.0]
    gradient = zero(prob.u0)
    Enzyme.autodiff(
        Enzyme.Reverse, Enzyme.Const(objective), Enzyme.Active,
        Enzyme.Duplicated(copy(prob.u0), gradient)
    )
    @test gradient ≈ [2.0, 6.0] atol = 1.0e-6

    solution = solve(prob, Descent(0.01); maxiters = 1, save_best = false)
    @test solution.original_sol.u ≈ [2.98, 0.94] atol = 1.0e-7

    # Control: the plain Dense chain u(x) = wx has objective (w - 2)^2. At m = 1 the
    # adaptive chain must match its objective, weight gradient and weight update.
    plain_chain = Chain(
        Dense(1 => 1; use_bias = false, init_weight = (_, dims...) -> fill(3.0, dims))
    )
    plain_disc = PhysicsInformedNN(plain_chain, GridTraining(0.25); rng = Xoshiro(3))
    plain_prob = discretize(system, plain_disc)
    plain_objective(θ) = plain_prob.f(θ, plain_prob.p)
    @test plain_prob.f.adtype isa AutoEnzyme
    @test plain_prob.u0 == [3.0]
    @test plain_objective(plain_prob.u0) ≈ objective(prob.u0)
    plain_gradient = zero(plain_prob.u0)
    Enzyme.autodiff(
        Enzyme.Reverse, Enzyme.Const(plain_objective), Enzyme.Active,
        Enzyme.Duplicated(copy(plain_prob.u0), plain_gradient)
    )
    @test plain_gradient[1] ≈ 2.0 atol = 1.0e-6
    @test gradient[1] ≈ plain_gradient[1]
    plain_solution = solve(plain_prob, Descent(0.01); maxiters = 1, save_best = false)
    @test plain_solution.original_sol.u[1] ≈ 2.98 atol = 1.0e-7
    @test solution.original_sol.u[1] ≈ plain_solution.original_sol.u[1]
end
