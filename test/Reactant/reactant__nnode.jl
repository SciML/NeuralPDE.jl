using OptimizationReactant
include(joinpath(@__DIR__, "..", "helpers", "nnode_reactant_fixtures.jl"))
using Optimization: OptimizationFunction, OptimizationProblem
using OptimizationOptimisers: OptimizationOptimisers
using Optimisers: Adam, Descent
using ADTypes: AutoReactant

const PROB_S = ODEProblem(nr_fS, NR_u0S, NR_TSPAN, NR_pS)

@testset "T2b: solve uses the AutoReactant loss it builds" begin
    chain = nr_chain(1)
    ps = nr_params(chain, Float64)
    alg = NNODE(chain, Descent(0.01), ps; strategy = GridTraining(NR_DX), adtype = AutoReactant())
    sol = solve(PROB_S, alg; maxiters = 5, verbose = false)

    phi, θ0 = nr_phi_theta(chain, 0.0, NR_u0S, ps)
    loss = NeuralPDE.generate_loss(
        GridTraining(NR_DX), phi, nr_fS, true, NR_TSPAN, NR_pS, true, false, false;
        adtype = AutoReactant()
    )
    hand = solve(
        OptimizationProblem(OptimizationFunction(loss, AutoReactant()), θ0, NR_GRID), Descent(0.01);
        maxiters = 5
    )
    @test nr_relnorm(sol.original.u, hand.u) ≤ 1.0e-12
end

# K = 500 and atol = 5e-3: the legacy default path (Zygote, forward differences) on master 3887ece8 reaches
# 2.13e-3 (scalar) and 2.06e-3 (system) with the same networks, seeds and K; atol is twice that, rounded up.
@testset "T8: accuracy on a grid disjoint from the training grid" begin
    chain = nr_chain(1)
    alg = NNODE(chain, Adam(0.01), nr_params(chain); strategy = GridTraining(NR_DX), adtype = AutoReactant())
    sol = solve(PROB_S, alg; maxiters = 500, verbose = false)
    err = maximum(abs, [sol(t) - nr_uS(t) for t in NR_EVAL])
    @info "T8 S (Float32 θ, Float64 t)" err ratio_to_legacy = err / 2.1305e-3
    @test err ≤ 5.0e-3

    chain = nr_chain(2)
    alg = NNODE(
        chain, Adam(0.01), nr_params(chain, Float64);
        strategy = GridTraining(NR_DX), ode_batch_eval = true, adtype = AutoReactant()
    )
    sol = solve(ODEProblem(nr_fVb, NR_u0V, NR_TSPAN, NR_pV), alg; maxiters = 500, verbose = false)
    err = maximum(t -> maximum(abs, sol(t) .- nr_uV(t)), NR_EVAL)
    @info "T8 V batched (Float64)" err ratio_to_legacy = err / 2.0594e-3
    @test err ≤ 5.0e-3
end

# Complex weights and states through the whole optimisation path. Progress criterion, not accuracy: a prototype of this
# loss went from 110.4 to 0.687 in 300 Adam steps, so a 10× decrease leaves a wide margin.
@testset "T12: complex Bloch system through solve" begin
    chain = nr_chainC()
    ps = nr_params(chain)
    prob = ODEProblem(nr_fC, nr_u0C(), NR_TSPAN_C, NR_pC)
    alg = NNODE(chain, Adam(0.01), ps; strategy = GridTraining(NR_DX), adtype = AutoReactant())
    sol = solve(prob, alg; maxiters = 300, verbose = false)
    grid = collect(NR_TSPAN_C[1]:NR_DX:NR_TSPAN_C[2])
    L0 = nr_loss_exact(chain, nr_st(chain), 0.0, nr_u0C(), nr_fC, NR_pC, ps, grid)
    @test eltype(first(sol.u)) <: Complex
    @test sol.original.objective isa Real
    @test sol.original.objective ≤ L0 / 10
end

@testset "T9: options outside the AutoReactant scope are rejected" begin
    chain = nr_chain(1)
    ps = nr_params(chain, Float64)
    reactant_alg(; kw...) = NNODE(chain, Adam(0.01), ps; adtype = AutoReactant(), kw...)
    grid_alg(; kw...) = reactant_alg(; strategy = GridTraining(NR_DX), kw...)
    try_solve(alg; prob = PROB_S, kw...) = solve(prob, alg; maxiters = 1, verbose = false, kw...)

    ts = collect(0.0:0.1:1.0)
    dataset = [nr_uS.(ts), ts, fill(0.1, length(ts))]

    @test_throws ArgumentError try_solve(reactant_alg())
    @test_throws ArgumentError try_solve(reactant_alg(; strategy = QuadratureTraining()))
    @test_throws ArgumentError try_solve(reactant_alg(; strategy = StochasticTraining(100)))
    @test_throws ArgumentError try_solve(reactant_alg(; strategy = WeightedIntervalTraining([0.5, 0.5], 100)))
    @test_throws ArgumentError try_solve(grid_alg(; batch = false))
    @test_throws ArgumentError try_solve(grid_alg(; param_estim = true, dataset))
    @test_throws ArgumentError try_solve(grid_alg(; dataset))
    @test_throws ArgumentError try_solve(grid_alg(; estim_collocate = true, dataset))
    @test_throws ArgumentError try_solve(grid_alg(; additional_loss = (sol, θ) -> 0.0))
    @test_throws ArgumentError try_solve(grid_alg(); tstops = [0.5])

    # A batched RHS of the wrong shape is rejected as on the BatchedRHS path, not silently reshaped.
    chain2 = nr_chain(2)
    bad = NNODE(
        chain2, Adam(0.01), nr_params(chain2, Float64);
        strategy = GridTraining(NR_DX), ode_batch_eval = true, adtype = AutoReactant()
    )
    @test_throws DimensionMismatch try_solve(
        bad; prob = ODEProblem((u, p, t) -> vec(nr_fVb(u, p, t)), NR_u0V, NR_TSPAN, NR_pV)
    )
    # Shapes that would broadcast silently against the derivative: 1×N for 2×N, and 1 for N.
    @test_throws DimensionMismatch try_solve(
        bad; prob = ODEProblem((u, p, t) -> nr_fVb(u, p, t)[1:1, :], NR_u0V, NR_TSPAN, NR_pV)
    )
    bad_scalar = NNODE(
        chain, Adam(0.01), ps; strategy = GridTraining(NR_DX), ode_batch_eval = true, adtype = AutoReactant()
    )
    @test_throws DimensionMismatch try_solve(
        bad_scalar; prob = ODEProblem((u, p, t) -> u[1:1], NR_u0S, NR_TSPAN, NR_pS)
    )

    legacy = NNODE(chain, Adam(0.01), ps; strategy = GridTraining(NR_DX), autodiff = true)
    @test_throws ArgumentError try_solve(legacy)
end
