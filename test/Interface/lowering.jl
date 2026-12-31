include(joinpath(@__DIR__, "..", "helpers", "pinn_setup.jl"))
using ModelingToolkitBase: get_domain, get_ps, getdefault
using SymbolicIndexingInterface: getu, getp
using Zygote, ForwardDiff, Enzyme, LinearAlgebra, Statistics, ADTypes, ComponentArrays

@parameters x y
@variables u(..)
Dx = Differential(x)
Dxx = Differential(x)^2
Dyy = Differential(y)^2
eq = Dxx(u(x, y)) + Dyy(u(x, y)) ~ -sinpi(x) * sinpi(y)
bcs = [u(0, y) ~ 0.0, u(1, y) ~ 0.0, u(x, 0) ~ 0.0, u(x, 1) ~ 0.0]
domains = [x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
@named pde_system = PDESystem(eq, bcs, domains, [x, y], [u(x, y)])
chain = Chain(Dense(2, 8, σ), Dense(8, 1))
disc = PhysicsInformedNN(chain, GridTraining(0.1); rng = Xoshiro(1))
prob = discretize(pde_system, disc)
md = pinn_metadata(prob)
net = only(md.networks)
apply = getdefault(net.NN)
θ = prob.u0

@testset "default AD for objective paths" begin
    default = AutoEnzyme
    @test prob.f.adtype isa default
    dgm_disc = DeepGalerkin(
        2, 1, 4, 1, tanh, tanh, identity, GridTraining(0.5); rng = Xoshiro(2)
    )
    @test discretize(pde_system, dgm_disc).f.adtype isa default
    @test discretize(pde_system, dgm_disc; adtype = AutoZygote()).f.adtype isa AutoZygote
    loss_disc = let data = "ab"
        PhysicsInformedNN(
            chain, GridTraining(0.5); rng = Xoshiro(4), additional_loss = function (phi, θ, p)
                out = phi.u([0.5 0.25; 0.5 0.25], θ.u)
                buf = similar(out, length(data))
                for i in eachindex(buf)
                    buf[i] = out[i]
                end
                return sum(abs2, buf)
            end
        )
    end
    loss_prob = discretize(pde_system, loss_disc)
    @test loss_prob.f.adtype isa default
    g_fd = ForwardDiff.gradient(w -> loss_prob.f(w, loss_prob.p), loss_prob.u0)
    # Adam's callback sees the gradient at `state.u` before the update is applied.
    g_default = Ref{Vector{Float64}}()
    solve(
        loss_prob, Adam(0.001); maxiters = 1, callback = function (state, l)
            @test state.u == loss_prob.u0
            g_default[] = copy(state.grad)
            return false
        end
    )
    @test g_default[] ≈ g_fd rtol = 1.0e-6
    data = [0.3 0.1]
    capture_disc = PhysicsInformedNN(
        chain, GridTraining(0.5); rng = Xoshiro(5), additional_loss = function (phi, θ, p)
            return sum(abs2, phi.u([0.5 0.25; 0.5 0.25], θ.u) .- data)
        end
    )
    # Selection only: an `additional_loss` that captures arrays keeps the default
    # backend because the closure is not inspected. Integrity of those captures
    # under reverse-mode AD is covered by the testset below.
    @test discretize(pde_system, capture_disc).f.adtype isa default
    @parameters s τ
    @variables v(..)
    integral = Integral(τ in Interval(0.0, s))
    @named integral_sys = PDESystem(
        integral(v(τ)) ~ s^2 / 2, [v(0.0) ~ 0.0],
        [s ∈ Interval(0.0, 1.0)], [s], [v(s)]
    )
    integral_disc = PhysicsInformedNN(
        Chain(Dense(1, 1)), GridTraining(0.5); rng = Xoshiro(3)
    )
    @test discretize(integral_sys, integral_disc).f.adtype isa AutoZygote
    @test discretize(integral_sys, integral_disc; adtype = AutoEnzyme()).f.adtype isa AutoEnzyme
end

@testset "lowered residual matches a manual finite-difference computation" begin
    block = md.blocks[1]
    X = getp(prob, block.xs)(prob)
    @test size(X) == (2, 81)
    f(X) = apply(X, θ)
    ε = eps(Float64)^(1 / 4)
    uxx = (f(X .+ [ε, 0.0]) .+ f(X .- [ε, 0.0]) .- 2 .* f(X)) ./ ε^2
    uyy = (f(X .+ [0.0, ε]) .+ f(X .- [0.0, ε]) .- 2 .* f(X)) ./ ε^2
    manual = uxx .+ uyy .+ sinpi.(X[1:1, :]) .* sinpi.(X[2:2, :])
    @test getu(prob, block.residual)(prob) ≈ manual
    bc = md.blocks[2]
    Xb = getp(prob, bc.xs)(prob)
    @test size(Xb) == (1, 11)
    @test getu(prob, bc.residual)(prob) ≈ f(vcat(zeros(1, 11), Xb))
    manual_cost = mean(abs2, manual) + sum(
        mean(abs2, getu(prob, b.residual)(prob)) for b in md.blocks[2:end]
    )
    @test prob.f(θ, prob.p) ≈ manual_cost
end

@testset "gradients agree across AD backends" begin
    g_fd = ForwardDiff.gradient(u -> prob.f(u, prob.p), θ)
    g_zy = Zygote.gradient(u -> prob.f(u, prob.p), θ)[1]
    @test g_zy ≈ g_fd rtol = 1.0e-6
    enzyme = AutoEnzyme(;
        mode = Enzyme.set_runtime_activity(Enzyme.Reverse), function_annotation = Enzyme.Const
    )
    for adtype in (NeuralPDE.default_adtype(), enzyme, AutoForwardDiff())
        p = discretize(pde_system, disc; adtype)
        @test p.f.adtype === adtype
        res = solve(p, Adam(0.001); maxiters = 50)
        @test res.original_sol.objective < prob.f(θ, prob.p)
    end
end

@testset "Enzyme preserves captured additional-loss data" begin
    captured_xs = [0.2 0.4 0.6 0.8; 0.2 0.4 0.6 0.8]
    captured_ys = zeros(1, 4)
    additional_loss = (phi, θ, p) -> mean(abs2, phi.u(captured_xs, θ.u) .- captured_ys)
    captured_disc = PhysicsInformedNN(
        chain, GridTraining(0.5); rng = Xoshiro(3), additional_loss
    )
    captured_prob = discretize(pde_system, captured_disc)
    captured_xs_before, captured_ys_before = copy(captured_xs), copy(captured_ys)
    restore!() = (captured_xs .= captured_xs_before; captured_ys .= captured_ys_before)
    @test captured_prob.f.adtype === NeuralPDE.default_adtype()
    # the adtype whose reverse pass overwrote captured arrays in #1170
    runtime_enzyme = AutoEnzyme(;
        mode = Enzyme.set_runtime_activity(Enzyme.Reverse), function_annotation = Enzyme.Const
    )

    g_fd = ForwardDiff.gradient(θ -> captured_prob.f(θ, captured_prob.p), captured_prob.u0)
    let first_objective = (f, θ, p) -> (v = f(θ, p); v isa AbstractFloat ? v : first(v))
        for mode in (Enzyme.Reverse, Enzyme.set_runtime_activity(Enzyme.Reverse))
            restore!()
            g_enzyme = zero(captured_prob.u0)
            Enzyme.autodiff(
                mode, Enzyme.Const(first_objective), Enzyme.Active,
                Enzyme.Const(captured_prob.f.f),
                Enzyme.Duplicated(captured_prob.u0, g_enzyme), Enzyme.Const(captured_prob.p)
            )
            @test g_enzyme ≈ g_fd rtol = 1.0e-6
            @test captured_xs == captured_xs_before
            @test captured_ys == captured_ys_before
        end
    end

    restore!()
    solve(captured_prob, Adam(0.001); maxiters = 2)
    @test captured_xs == captured_xs_before
    @test captured_ys == captured_ys_before

    restore!()
    runtime_prob = discretize(pde_system, captured_disc; adtype = runtime_enzyme)
    solve(runtime_prob, Adam(0.001); maxiters = 2)
    @test captured_xs == captured_xs_before
    @test captured_ys == captured_ys_before
end

@testset "resampling and remake" begin
    sdisc = PhysicsInformedNN(chain, StochasticTraining(50; bcs_points = 20); rng = Xoshiro(2))
    sprob = discretize(pde_system, sdisc)
    smd = pinn_metadata(sprob)
    X0 = copy(getp(sprob, smd.blocks[1].xs)(sprob))
    @test size(X0) == (2, 50)
    @test size(getp(sprob, smd.blocks[2].xs)(sprob)) == (1, 20)
    resample!(sprob)
    X1 = getp(sprob, smd.blocks[1].xs)(sprob)
    @test X1 != X0
    @test all(0 .<= X1 .<= 1)
    gdisc = PhysicsInformedNN(chain, GridTraining(0.1); rng = Xoshiro(2))
    gprob = discretize(pde_system, gdisc)
    Xg = copy(getp(gprob, pinn_metadata(gprob).blocks[1].xs)(gprob))
    resample!(gprob)
    @test getp(gprob, pinn_metadata(gprob).blocks[1].xs)(gprob) == Xg
    new_points = rand(Xoshiro(3), 2, 81)
    rprob = remake(prob; p = [md.blocks[1].xs => new_points])
    @test getp(rprob, md.blocks[1].xs)(rprob) == new_points
    @test rprob.f(θ, rprob.p) != prob.f(θ, prob.p)
    # transfer learning: warm start from trained weights
    res = solve(prob, Adam(0.01); maxiters = 20)
    wprob = remake(prob; u0 = res.original_sol.u)
    @test wprob.u0 == res.original_sol.u
end

@testset "cost weights and quadrature weights" begin
    wprob = discretize(pde_system, disc; weights = [1.0, 10.0, 10.0, 10.0, 10.0])
    costs = [mean(abs2, getu(prob, b.residual)(prob)) for b in md.blocks]
    @test wprob.f(θ, wprob.p) ≈ costs[1] + 10 * sum(costs[2:end])
    qdisc = PhysicsInformedNN(chain, QuadratureTraining(; quadrature_alg = GaussLegendre(n = 5)))
    qprob = discretize(pde_system, qdisc)
    qmd = pinn_metadata(qprob)
    W = getp(qprob, qmd.blocks[1].w)(qprob)
    @test size(W) == (1, 25)
    @test sum(W) ≈ 1.0
    @test_throws ArgumentError discretize(
        pde_system, PhysicsInformedNN(chain, QuadratureTraining())
    )
end

@testset "initial parameters and eltype" begin
    ps = ComponentArrays.ComponentArray(Lux.initialparameters(Xoshiro(0), chain))
    idisc = PhysicsInformedNN(chain, GridTraining(0.1); init_params = collect(ps))
    iprob = discretize(pde_system, idisc)
    @test iprob.u0 == collect(ps)
    @test_throws ArgumentError PhysicsInformedNN(chain, GridTraining(0.1); init_params = [1.0]) |>
        d -> discretize(pde_system, d)
    fdisc = PhysicsInformedNN(chain, GridTraining(0.1); init_params = Float32.(collect(ps)))
    fprob = discretize(pde_system, fdisc)
    @test eltype(fprob.u0) == Float32
    @test fprob.f(fprob.u0, fprob.p) isa Float32
    @parameters a b
    @named param_system = PDESystem(
        Dxx(u(x, y)) + a * Dyy(u(x, y)) ~ b, bcs, domains, [x, y], [u(x, y)], [a, b];
        initial_conditions = Dict(a => 1.1)
    )
    pprob = discretize(param_system, fdisc; p = [b => 2.1])
    @test getp(pprob, a)(pprob) === 1.1f0
    @test getp(pprob, b)(pprob) === 2.1f0
    @test pprob.f(pprob.u0, pprob.p) isa Float32
    for init in (Lux.initialparameters(Xoshiro(0), chain), ps, [ps])
        nprob = discretize(pde_system, PhysicsInformedNN(chain, GridTraining(0.1); init_params = init))
        @test nprob.u0 == collect(ps)
    end
    # Fields in another order than the network's
    nt = Lux.initialparameters(Xoshiro(0), chain)
    flip(l) = (; bias = l.bias, weight = l.weight)
    reordered = (; layer_2 = flip(nt.layer_2), layer_1 = flip(nt.layer_1))
    for init in (reordered, ComponentArrays.ComponentArray(reordered), [reordered])
        nprob = discretize(pde_system, PhysicsInformedNN(chain, GridTraining(0.1); init_params = init))
        @test nprob.u0 == collect(ps)
    end
    @test_throws "has the fields" discretize(
        pde_system, PhysicsInformedNN(chain, GridTraining(0.1); init_params = (; nt.layer_1))
    )
end

optimization_reactant_loaded = try
    @eval using OptimizationReactant
    # the package can load without a functional XLA backend (e.g. 32-bit
    # platforms with no Reactant_jll client); probe the client the test needs
    OptimizationReactant.Reactant.to_rarray(Float64[1.0])
    true
catch
    false
end

if optimization_reactant_loaded
    @testset "AutoReactant backend" begin
        @test Base.get_extension(NeuralPDE, :NeuralPDEOptimizationReactantExt) !== nothing
        @test NeuralPDE.default_adtype() isa ADTypes.AutoReactant
        rprob = discretize(pde_system, disc)
        @test rprob.f.adtype isa ADTypes.AutoReactant
        res = solve(rprob, Adam(0.001); maxiters = 50)
        @test res.original_sol.objective < prob.f(θ, prob.p)
    end
end

@testset "general arguments lower with nn_vcat and literal-slot finite differences" begin
    @parameters x
    @variables u(..)
    Dx = Differential(x)
    # Exact network identity: apply(X, θ) = X, so Dx(u(2x)) = 2 at every point.
    chain = Chain(Dense(1, 1))
    init = [1.0, 0.0]
    domains = [x ∈ Interval(0.0, 1.0)]
    @named scaled = PDESystem(
        [Dx(u(2x)) ~ 2.0], [u(0.0) ~ 0.0], domains, [x], [u(x)]
    )
    sdisc = PhysicsInformedNN(chain, GridTraining(0.25); init_params = init, rng = Xoshiro(3))
    sprob = discretize(scaled, sdisc)
    smd = pinn_metadata(sprob)
    residual = getu(sprob, smd.blocks[1].residual)(sprob)
    @test residual ≈ zeros(size(residual)) atol = 1.0e-8

    apply = getdefault(only(smd.networks).NN)
    X = getp(sprob, smd.blocks[1].xs)(sprob)
    ε = eps(Float64)^(1 / 3)
    # Manual FD of the composition x ↦ apply(2x): (f(2(x+ε)) - f(2(x-ε))) / (2ε).
    manual = (apply(2 .* (X .+ ε), init) .- apply(2 .* (X .- ε), init)) ./ (2ε)
    @test residual .+ 2 ≈ manual atol = 1.0e-8
    @test manual ≈ fill(2.0, size(manual)) atol = 1.0e-8

    @named shifted = PDESystem(
        [u(x + 1) - u(x) ~ 1.0], [u(0.0) ~ 0.0], domains, [x], [u(x)]
    )
    shdisc = PhysicsInformedNN(chain, GridTraining(0.25); init_params = init, rng = Xoshiro(4))
    shprob = discretize(shifted, shdisc)
    shmd = pinn_metadata(shprob)
    # Identity network: u(x + 1) - u(x) = 1.
    @test getu(shprob, shmd.blocks[1].residual)(shprob) ≈
        zeros(1, size(getp(shprob, shmd.blocks[1].xs)(shprob), 2)) atol = 1.0e-12

    # Two-input network; both inputs enter the analytic expectation so an incorrect
    # second row (e.g. `x` instead of `1 - x`) cannot cancel.
    @parameters t
    chain2 = Chain(Dense(2, 1))
    init2 = [3.0, 5.0, 0.0]  # weights [3, 5], bias 0 → output = 3a + 5b
    @named mixed2 = PDESystem(
        [u(t, 1 - x) ~ 3t + 5(1 - x)], [u(0.0, 0.0) ~ 0.0],
        [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0)], [t, x], [u(t, x)]
    )
    mdisc = PhysicsInformedNN(chain2, GridTraining(0.25); init_params = init2, rng = Xoshiro(8))
    mprob = discretize(mixed2, mdisc)
    mmd = pinn_metadata(mprob)
    @test occursin("nn_vcat", string(mmd.blocks[1].residual))
    @test getu(mprob, mmd.blocks[1].residual)(mprob) ≈
        zeros(size(getu(mprob, mmd.blocks[1].residual)(mprob))) atol = 1.0e-12

    # A literal in a mixed call keeps the plain-call finite-difference convention: the
    # shift of `Dx` translates the literal slot as well as the argument `2x`. Declared
    # signature u(x, y) so the literal occupies the differentiated slot; exact network
    # u(a, b) = 3a + 5b ⇒ u(ε, 2(x + ε)) = 3ε + 10(x + ε) ⇒ Dx = 3 + 10 = 13. The same
    # value results when a domain for `2x` is declared explicitly; it is not required.
    @parameters y
    chain_xy = Chain(Dense(2, 1))
    init_xy = [3.0, 5.0, 0.0]
    xy_domains = [x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    @testset "Dx(u(0, 2x)) with $label domains" for (label, doms) in [
            ("coordinate", xy_domains),
            ("explicit 2x", vcat(xy_domains, [(2x) ∈ Interval(0.0, 2.0)])),
        ]
        @named litgen = PDESystem(
            [Dx(u(0.0, 2x)) ~ 13.0], [u(0.0, 0.0) ~ 0.0], doms, [x, y], [u(x, y)]
        )
        lgdisc = PhysicsInformedNN(
            chain_xy, GridTraining(0.25); init_params = init_xy, rng = Xoshiro(9)
        )
        lgprob = discretize(litgen, lgdisc)
        lgmd = pinn_metadata(lgprob)
        lg_residual = getu(lgprob, lgmd.blocks[1].residual)(lgprob)
        @test lg_residual ≈ zeros(size(lg_residual)) atol = 1.0e-7
        # Manual FD of x ↦ apply([0 + ε; 2(x + ε)]): the literal row moves with the shift.
        apply_xy = getdefault(only(lgmd.networks).NN)
        Xl = getp(lgprob, lgmd.blocks[1].xs)(lgprob)  # free ivs of Dx(u(0,2x)): only x
        ε1 = eps(Float64)^(1 / 3)
        Xp = vcat(fill(ε1, 1, size(Xl, 2)), 2 .* (Xl .+ ε1))
        Xm = vcat(fill(-ε1, 1, size(Xl, 2)), 2 .* (Xl .- ε1))
        manual_litgen = (apply_xy(Xp, init_xy) .- apply_xy(Xm, init_xy)) ./ (2ε1)
        @test lg_residual .+ 13 ≈ manual_litgen atol = 1.0e-7
        @test manual_litgen ≈ fill(13.0, size(manual_litgen)) atol = 1.0e-7
    end

    # Plain calls nested in a general argument follow the same convention: literals in
    # plain calls translate with the outer shift. Expected values are hand algebra of
    # u(a,b)=3a+5b, e.g. Dx(u(u(0,y),2x)): u(u(ε,y),2(x+ε)) = 3(3ε + 5y) + 10(x+ε) ⇒ 19.
    xy_residual = function (eq)
        sys = PDESystem(
            [eq], [u(0.0, 0.0) ~ 0.0], xy_domains, [x, y], [u(x, y)]; name = :nested
        )
        pdisc = PhysicsInformedNN(
            chain_xy, GridTraining(0.25); init_params = init_xy, rng = Xoshiro(10)
        )
        p = discretize(sys, pdisc)
        return getu(p, pinn_metadata(p).blocks[1].residual)(p)
    end
    for eq in [
            Dx(u(u(0.0, y), 2x)) ~ 19.0,
            Dx(u(u(0.0, x), 2x)) ~ 34.0,
            u(Dx(u(0.0, y)), 2x) ~ 9 + 10x,
            Dx(u(Dx(u(0.0, y)), 2x)) ~ 10.0,
        ]
        r = xy_residual(eq)
        @test r ≈ zeros(size(r)) atol = 1.0e-7
    end
    # A derivative along a variable that occurs only in a literal slot of a mixed call is
    # the boundary derivative of that slot, as for a plain call: Dx(u(0, 2y)) = ∂u/∂a = 3.
    for eq in [
            Dx(u(0.0, 2y)) ~ 3.0,
            Dx(u(u(0.0, y), 2y)) ~ 9.0,
            Dx(u(0.0, 2y)) + u(x, y) ~ 3 + 3x + 5y,
        ]
        r = xy_residual(eq)
        @test r ≈ zeros(size(r)) atol = 1.0e-7
    end

    @named reflected = PDESystem(
        [u(1 - x) ~ u(x)], [u(0.0) ~ 0.0], domains, [x], [u(x)]
    )
    rdisc = PhysicsInformedNN(chain, GridTraining(0.25); init_params = init, rng = Xoshiro(4))
    rprob = discretize(reflected, rdisc)
    rmd = pinn_metadata(rprob)
    Xr = getp(rprob, rmd.blocks[1].xs)(rprob)
    # Identity network: u(1 - x) - u(x) = (1 - x) - x = 1 - 2x.
    @test getu(rprob, rmd.blocks[1].residual)(rprob) ≈ 1 .- 2 .* Xr

    @named nested = PDESystem(
        [u(2 * (1 - x)) ~ 2 * (1 - x)], [u(0.0) ~ 0.0], domains, [x], [u(x)]
    )
    ndisc = PhysicsInformedNN(chain, GridTraining(0.25); init_params = init, rng = Xoshiro(5))
    nprob = discretize(nested, ndisc)
    nmd = pinn_metadata(nprob)
    Xn = getp(nprob, nmd.blocks[1].xs)(nprob)
    @test getu(nprob, nmd.blocks[1].residual)(nprob) ≈ zeros(size(Xn)) atol = 1.0e-12

    # A single plain argument lowers to one row, with no nn_vcat stacking.
    @named plain = PDESystem(
        [Dx(u(x)) ~ 1.0], [u(0.0) ~ 0.0], domains, [x], [u(x)]
    )
    pdisc = PhysicsInformedNN(chain, GridTraining(0.25); init_params = init, rng = Xoshiro(6))
    pprob = discretize(plain, pdisc)
    @test !occursin("nn_vcat", string(pinn_metadata(pprob).blocks[1].residual))
end

@testset "reflected argument resolves its free independent variable" begin
    # Exact trial field v(t) = a t, so v(1 - t) = a(1 - t) and Dt(v(1 - t)) = -a.
    # The reflected argument is a composition, not an independent variable: the
    # variable map must resolve the domain and network input slot through declared `t`.
    @parameters t a
    @variables v(..)
    Dt = Differential(t)
    domains = [t ∈ Interval(0.0, 1.0)]
    @named reflected = PDESystem(
        [Dt(v(1 - t)) ~ -a], [v(0.0) ~ 0.0], domains, [t], [v(t)], [a]
    )
    chain = Chain(Dense(1, 1))
    aval = 3.0
    disc = PhysicsInformedNN(
        chain, GridTraining(0.25); init_params = [aval, 0.0], rng = Xoshiro(12)
    )
    vop = operation(Symbolics.unwrap(v(t)))
    vmap = NeuralPDE.PDEBase.VariableMap(reflected, disc)
    @test isequal(only(vmap.args[vop]), Symbolics.unwrap(t))
    @test isequal(only(vmap.x̄), Symbolics.unwrap(t))
    @test haskey(vmap.intervals, Symbolics.unwrap(t))
    @test !any(k -> isequal(k, Symbolics.unwrap(1 - t)), keys(vmap.intervals))

    sdisc = symbolic_discretize(reflected, disc)
    md = pinn_metadata(sdisc)
    @test isequal(only(md.varmap.args[vop]), Symbolics.unwrap(t))
    @test isequal(only(only(md.networks).args), Symbolics.unwrap(t))
    @test isequal(get_domain(md.pdesys), get_domain(reflected))
    prob = discretize(reflected, disc; p = [a => aval])
    residual = getu(prob, pinn_metadata(prob).blocks[1].residual)(prob)
    @test maximum(abs, residual) < 1.0e-8

    # Both calls share the declared signature `v(t)`; the map must still hold `v` and `t`
    # when no boundary condition mentions them. The residual is v(1 - t) - v(t) = a(1 - 2t).
    @named symmetric = PDESystem([v(1 - t) ~ v(t)], Equation[], domains, [t], [v(t)])
    sprob = discretize(symmetric, disc)
    smd = pinn_metadata(sprob)
    @test haskey(smd.varmap.args, vop)
    @test isequal(smd.varmap.x̄, [Symbolics.unwrap(t)])
    block = only(smd.blocks)
    ts = vec(sprob.ps[block.xs])
    @test vec(getu(sprob, block.residual)(sprob)) ≈ aval .* (1 .- 2 .* ts)

    @parameters x y
    @variables w(..)
    @named partial = PDESystem(
        [w(x, 1 - y) ~ w(x, y)], Equation[], [x ∈ Interval(0.0, 1.0)], [x, y], [w(x, y)]
    )
    disc2d = PhysicsInformedNN(Chain(Dense(2, 1)), GridTraining(0.25); rng = Xoshiro(13))
    @test_throws "Could not find domain for variable y" symbolic_discretize(partial, disc2d)
end

@testset "reflected argument of a complex-valued variable" begin
    # PDEBase splits `z` into real and imaginary networks. The exact trial field
    # z(t) = (0.4t + 0.1) + (0.2t + 0.3)im gives Dt(z(1 - t)) = -0.4 - 0.2im.
    @parameters t
    @variables z(..)::Complex
    Dt = Differential(t)
    @named reflected = PDESystem(
        [Dt(z(1 - t)) ~ -0.4 - 0.2im], [z(0.0) ~ 0.1 + 0.3im],
        [t ∈ Interval(0.0, 1.0)], [t], [z(t)]
    )
    disc = PhysicsInformedNN(
        [Chain(Dense(1, 1)), Chain(Dense(1, 1))], GridTraining(0.25);
        init_params = [[0.4, 0.1], [0.2, 0.3]], rng = Xoshiro(14)
    )
    prob = discretize(reflected, disc)
    blocks = pinn_metadata(prob).blocks
    @test length(blocks) == 4
    for block in blocks
        @test maximum(abs, getu(prob, block.residual)(prob)) < 1.0e-8
    end
end

@testset "variable map construction generates no analytic code" begin
    # No evaluator can be generated from an implicit relation, which has no call on its
    # left-hand side; only the supplied `analytic_func` evaluates it.
    @parameters t
    @variables v(..)
    @named implicit = PDESystem(
        [Differential(t)(v(t)) ~ 2.0], [v(0.0) ~ 0.0], [t ∈ Interval(0.0, 1.0)], [t], [v(t)];
        analytic = [0 ~ v(t) - 2t], analytic_func = [v(t) => (p, t) -> 2t]
    )
    disc = PhysicsInformedNN(Chain(Dense(1, 1)), GridTraining(0.25); rng = Xoshiro(15))
    vmap = NeuralPDE.PDEBase.VariableMap(implicit, disc)
    @test isequal(vmap.args[operation(Symbolics.unwrap(v(t)))], [Symbolics.unwrap(t)])
    @test isequal(vmap.x̄, [Symbolics.unwrap(t)])
end

@testset "discretization leaves the caller's domains untouched" begin
    @parameters x y τ
    @variables u(..)
    Dx = Differential(x)
    I = Integral(τ in DomainSets.ClosedInterval(0.0, 1.0))
    # Exact network u(a, b) = 3a + 5b.
    chain = Chain(Dense(2, 1))
    init = [3.0, 5.0, 0.0]
    disc = PhysicsInformedNN(chain, GridTraining(0.25); init_params = init, rng = Xoshiro(11))
    residual(prob) = getu(prob, pinn_metadata(prob).blocks[1].residual)(prob)

    # `2x` is a composed evaluation argument and `τ` is bound by the integral; neither
    # is an independent variable needing a domain.
    @testset "$label" for (label, eqs) in [
            ("shifted-literal derivative", [Dx(u(0.0, 2x)) ~ 13.0]),
            ("integral over a scaled call", [I(u(0.0, 2y)) ~ 10y]),
        ]
        domains = [x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
        saved = copy(domains)
        @named sys = PDESystem(eqs, [u(0.0, 0.0) ~ 0.0], domains, [x, y], [u(x, y)])
        for _ in 1:2
            prob = discretize(sys, disc)
            @test isequal(domains, saved)
            @test isequal(get_domain(sys), saved)
            r = residual(prob)
            @test r ≈ zeros(size(r)) atol = 1.0e-7
        end
        # The discretization-local system keeps the name, parameters and declared domains.
        local_sys = pinn_metadata(discretize(sys, disc)).pdesys
        @test getfield(local_sys, :name) === getfield(sys, :name)
        @test isequal(get_ps(local_sys), get_ps(sys))
        @test isequal(get_domain(local_sys), saved)
    end

    # A declared collocation axis without a domain is reported, not synthesized, and the
    # failed call leaves the caller's domain vector alone.
    domains = [x ∈ Interval(0.0, 1.0)]
    saved = copy(domains)
    @named missing_axis = PDESystem(
        [Dx(u(x, y)) ~ 3.0], [u(0.0, y) ~ 0.0], domains, [x, y], [u(x, y)]
    )
    for _ in 1:2
        err = try
            discretize(missing_axis, disc)
            nothing
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("Could not find domain for variable y", sprint(showerror, err))
        @test isequal(domains, saved)
        @test isequal(get_domain(missing_axis), saved)
    end
end
