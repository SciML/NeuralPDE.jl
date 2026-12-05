include(joinpath(@__DIR__, "..", "helpers", "pinn_setup.jl"))
using ModelingToolkitBase: get_domain
using SymbolicIndexingInterface: getu

@testset "scaled argument against manufactured solution" begin
    # Exact solution u(x) = x^2 satisfies Dx(u(2x)) = 8x and u(2x) = 4 u(x).
    @parameters x
    @variables u(..)
    Dx = Differential(x)
    eqs = [Dx(u(2x)) ~ 8x, u(2x) ~ 4 * u(x)]
    bcs = [u(0.0) ~ 0.0, u(1.0) ~ 1.0]
    domains = [x ∈ Interval(0.0, 1.0)]
    @named pde_system = PDESystem(eqs, bcs, domains, [x], [u(x)])
    chain = Chain(Dense(1, 16, tanh), Dense(16, 16, tanh), Dense(16, 1))
    disc = PhysicsInformedNN(chain, GridTraining(0.05); rng = Xoshiro(7))
    md = pinn_metadata(symbolic_discretize(pde_system, disc))
    @test length(md.blocks) == 4
    prob = discretize(pde_system, disc)
    sol = train(prob; adam_iters = 1500, bfgs_iters = 2000)
    xs = 0:0.05:1
    @test maximum(abs, [sol(xi; dv = u(x)) - xi^2 for xi in xs]) < 0.05
end

@testset "shifted boundary argument with only the coordinate domains declared" begin
    # Exact network u(s, t) = 0.7s + 1.1t + 0.3 satisfies `Dx(u(x, y)) = 0.7` and the shifted
    # boundary `u(x, y + 0.25) = 0.7x + 1.1(y + 0.25) + 0.3`. Only `x` and `y` are declared; the
    # domain of the auxiliary argument `y + 0.25` is synthesized for the discretization only,
    # whether the caller passes the domains as a vector or as a tuple.
    @parameters x y
    @variables u(..)
    Dx = Differential(x)
    eqs = [Dx(u(x, y)) ~ 0.7]
    bcs = [u(x, y + 0.25) ~ 0.7x + 1.1 * (y + 0.25) + 0.3]
    disc = PhysicsInformedNN(
        Chain(Dense(2, 1)), GridTraining(0.25); init_params = [0.7, 1.1, 0.3], rng = Xoshiro(19)
    )
    @testset "$label" for (label, make_domains, T) in [
            ("vector", () -> [x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)], Vector),
            ("tuple", () -> (x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)), Tuple),
        ]
        domains = make_domains()
        saved = make_domains()
        @test domains isa T
        @named sys = PDESystem(eqs, bcs, domains, [x, y], [u(x, y)])
        @test get_domain(sys) isa T
        for _ in 1:2
            # Both public entry points synthesize the auxiliary domain.
            sdisc = symbolic_discretize(sys, disc)
            local_sys = pinn_metadata(sdisc).pdesys
            @test get_domain(local_sys) isa T
            @test length(get_domain(local_sys)) == length(saved) + 1
            prob = discretize(sys, disc)
            blocks = pinn_metadata(prob).blocks
            @test length(blocks) == 2
            # Float64 error of the default central difference, eps^(2/3) ≈ 4e-11.
            @test maximum(abs, getu(prob, blocks[1].residual)(prob)) < 1.0e-8
            # The shift is applied inside the argument expression, so the exact affine network
            # satisfies the shifted boundary to rounding error.
            @test maximum(abs, getu(prob, blocks[2].residual)(prob)) < 1.0e-12
            # The caller's domains keep their container type, length and entries.
            @test get_domain(sys) isa T
            @test isequal(domains, saved)
            @test isequal(get_domain(sys), saved)
        end
    end
end

@testset "delay condition against manufactured solution" begin
    # Exact solution u(t, x) = sinpi(2 * (x - t)) is 1-periodic in x, so
    # u(t, x + 1) = u(t, x), and satisfies the advection equation.
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    eq = Dt(u(t, x)) + Dx(u(t, x)) ~ 0
    bcs = [u(t, x + 1) ~ u(t, x), u(0, x) ~ sinpi(2x)]
    domains = [t ∈ Interval(0.0, 0.5), x ∈ Interval(0.0, 1.0)]
    @named pde_system = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
    chain = Chain(Dense(2, 16, tanh), Dense(16, 16, tanh), Dense(16, 1))
    disc = PhysicsInformedNN(chain, GridTraining(0.05); rng = Xoshiro(13))
    md = pinn_metadata(symbolic_discretize(pde_system, disc))
    delay = md.blocks[2]
    @test isequal(delay.ivs, [t, x])
    @test occursin("nn_vcat", string(delay.residual))
    # IC `u(0, x)` still pins `t` for GridTraining despite the delay call.
    pde_block = md.blocks[1]
    @test 0.0 in pde_block.pinned[1]
    @test isempty(pde_block.pinned[2])
    prob = discretize(pde_system, disc)
    sol = train(prob; adam_iters = 1000, bfgs_iters = 2000)
    analytic(t, x) = sinpi(2 * (x - t))
    ts = 0:0.1:0.5
    xs = 0:0.1:1
    @test maximum(abs, [sol(ti, xi; dv = u(t, x)) - analytic(ti, xi) for ti in ts, xi in xs]) < 0.1
    @test maximum(abs, [sol(ti, xi; dv = u(t, x)) - sol(ti, xi + 1; dv = u(t, x)) for ti in ts, xi in xs]) < 0.05
end

@testset "reflection argument against manufactured solution" begin
    # Exact solution u(x) = x^2. `Dx(u) = 2x` fixes u only up to a constant, which the
    # reflection condition alone determines; lowering `u(1 - x)` as `u(x)` would make
    # the condition `2u(x) = (1 - x)^2 + x^2`, inconsistent with the equation.
    @parameters x
    @variables u(..)
    Dx = Differential(x)
    eq = Dx(u(x)) ~ 2x
    bcs = [u(1 - x) + u(x) ~ (1 - x)^2 + x^2]
    domains = [x ∈ Interval(0.0, 1.0)]
    @named pde_system = PDESystem(eq, bcs, domains, [x], [u(x)])
    chain = Chain(Dense(1, 16, tanh), Dense(16, 16, tanh), Dense(16, 1))
    disc = PhysicsInformedNN(chain, GridTraining(0.05); rng = Xoshiro(17))
    prob = discretize(pde_system, disc)
    sol = train(prob; adam_iters = 1500, bfgs_iters = 2000)
    xs = 0:0.05:1
    @test maximum(abs, [sol(xi; dv = u(x)) - xi^2 for xi in xs]) < 0.05
end
