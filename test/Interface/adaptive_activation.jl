using ADTypes: AutoZygote
using DomainSets: Interval
using Lux: Lux, Chain, Dense
using NeuralPDE: AdaptiveActivation, Differential, GridTraining, PDESystem, PhysicsInformedNN,
    @named, @parameters, @variables, discretize, solve
using Optimisers: Descent
using Random: Xoshiro
using Test: @test, @testset, @test_throws
using Zygote: Zygote

@testset "AdaptiveActivation preserves batch shape and Float32 precision" begin
    x = Float32[1 0 -1; 0 0.5 2]
    layer = AdaptiveActivation(3, 1 / 3)
    ps, st = Lux.setup(Xoshiro(1), layer)
    y, new_st = layer(x, ps, st)
    @test size(y) == size(x)
    @test eltype(y) === Float32
    @test y == x
    @test new_st == st

    scaled = AdaptiveActivation(3, 0.5, abs2)
    ps, st = Lux.setup(Xoshiro(1), scaled)
    @test first(scaled(x, ps, st)) == abs2.(1.5f0 .* x)
    @test_throws ArgumentError AdaptiveActivation(0, 1 / 3)
    @test_throws ArgumentError AdaptiveActivation(3, Inf)

    double_precision = AdaptiveActivation(49, 1 / 49; T = Float64)
    ps, _ = Lux.setup(Xoshiro(1), double_precision)
    @test ps.multiplier == [1.0]
    @test eltype(ps.multiplier) === Float64
    n, a = 1.0f30, 1.0f20
    wide_product = AdaptiveActivation(n, a; T = Float64)
    @test first(Lux.setup(Xoshiro(1), wide_product)).multiplier == [Float64(n) * Float64(a)]

    large_scale = Int64(2)^53 + 1
    precise_product = AdaptiveActivation(large_scale, 1; T = BigFloat)
    @test first(Lux.setup(Xoshiro(1), precise_product)).multiplier == [BigFloat(large_scale)]
    integer_product = AdaptiveActivation(large_scale, 3; T = Float64)
    @test first(Lux.setup(Xoshiro(1), integer_product)).multiplier ==
        [Float64(big(large_scale) * 3)]
    rational_product = AdaptiveActivation(large_scale, 3 // 2; T = Float64)
    @test first(Lux.setup(Xoshiro(1), rational_product)).multiplier ==
        [Float64((big(large_scale) * 3) // 2)]
    # Float64(2^53 + 1) rounds to 2^53, so 1 // 2^53 equals inv(2^53 + 1) in Float64.
    # The exact product is 1 + 2^-53, which BigFloat represents.
    reciprocal_scale = Int64(2)^53
    near_reciprocal = AdaptiveActivation(
        reciprocal_scale + 1, 1 // reciprocal_scale; T = BigFloat
    )
    @test first(Lux.setup(Xoshiro(1), near_reciprocal)).multiplier ==
        [one(BigFloat) + BigFloat(2)^(-53)]

    adaptive = Chain(
        Dense(2 => 3), AdaptiveActivation(3, 1 / 3, abs2),
        Dense(3 => 4), AdaptiveActivation(3, 1 / 3, abs2), Dense(4 => 1)
    )
    plain = Chain(Dense(2 => 3, abs2), Dense(3 => 4, abs2), Dense(4 => 1))
    ps, st = Lux.setup(Xoshiro(2), adaptive)
    _, plain_st = Lux.setup(Xoshiro(3), plain)
    plain_ps = (; layer_1 = ps.layer_1, layer_2 = ps.layer_3, layer_3 = ps.layer_5)
    adaptive_out, _ = adaptive(x, ps, st)
    plain_out, _ = plain(x, plain_ps, plain_st)
    @test ps.layer_2.multiplier !== ps.layer_4.multiplier
    @test size(adaptive_out) == (1, 3)
    @test eltype(adaptive_out) === Float32
    @test adaptive_out == plain_out
end

@testset "PhysicsInformedNN trains the activation multiplier" begin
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
    prob = discretize(system, disc; adtype = AutoZygote())
    objective(θ) = prob.f(θ, prob.p)

    # With u(x) = 3mx the objective is (3m - 2)^2 and the boundary loss is zero.
    @test prob.u0 == [3.0, 1.0]
    @test objective(prob.u0) ≈ 1.0 atol = 1.0e-7
    gradient = only(Zygote.gradient(objective, prob.u0))
    @test gradient[2] ≈ 6.0 atol = 1.0e-6

    solution = solve(prob, Descent(0.01); maxiters = 1, save_best = false)
    @test solution.original_sol.u[2] ≈ 0.94 atol = 1.0e-7
    @test objective(solution.original_sol.u) < objective(prob.u0)

    # Control: the plain Dense chain u(x) = wx has objective (w - 2)^2. At m = 1 the
    # adaptive chain must match its objective, weight gradient and weight update.
    plain_chain = Chain(
        Dense(1 => 1; use_bias = false, init_weight = (_, dims...) -> fill(3.0, dims))
    )
    plain_disc = PhysicsInformedNN(plain_chain, GridTraining(0.25); rng = Xoshiro(3))
    plain_prob = discretize(system, plain_disc; adtype = AutoZygote())
    plain_objective(θ) = plain_prob.f(θ, plain_prob.p)
    @test plain_prob.u0 == [3.0]
    @test plain_objective(plain_prob.u0) ≈ objective(prob.u0)
    plain_gradient = only(Zygote.gradient(plain_objective, plain_prob.u0))
    @test plain_gradient[1] ≈ 2.0 atol = 1.0e-6
    @test gradient[1] ≈ plain_gradient[1]
    plain_solution = solve(plain_prob, Descent(0.01); maxiters = 1, save_best = false)
    @test plain_solution.original_sol.u[1] ≈ 2.98 atol = 1.0e-7
    @test solution.original_sol.u[1] ≈ plain_solution.original_sol.u[1]
end
