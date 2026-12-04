include(joinpath(@__DIR__, "..", "helpers", "pinn_setup.jl"))
using ModelingToolkitBase: getdefault
using SymbolicIndexingInterface: getu, getp
using Zygote, ForwardDiff, Enzyme, LinearAlgebra, Statistics, ADTypes, ComponentArrays
using StableRNGs: StableRNG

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

@testset "discretize is reproducible regardless of a preceding symbolic_discretize" begin
    rdisc = PhysicsInformedNN(chain, StochasticTraining(50; bcs_points = 20); rng = Xoshiro(7))
    prob_alone = discretize(pde_system, rdisc)

    sdisc = PhysicsInformedNN(chain, StochasticTraining(50; bcs_points = 20); rng = Xoshiro(7))
    symbolic_discretize(pde_system, sdisc)
    prob_after = discretize(pde_system, sdisc)

    @test prob_after.u0 == prob_alone.u0
    amd = pinn_metadata(prob_alone)
    bmd = pinn_metadata(prob_after)
    for (a, b) in zip(amd.blocks, bmd.blocks)
        @test getp(prob_after, b.xs)(prob_after) == getp(prob_alone, a.xs)(prob_alone)
    end
end

@testset "seeded deterministic resample!" begin
    sdisc = PhysicsInformedNN(chain, StochasticTraining(50; bcs_points = 20); rng = Xoshiro(2))
    sprob = discretize(pde_system, sdisc)
    smd = pinn_metadata(sprob)
    X0 = copy(getp(sprob, smd.blocks[1].xs)(sprob))
    saved_rng = copy(sdisc.rng)
    p1 = copy(sprob.p)
    p2 = copy(sprob.p)
    resample!(p1, smd; rng = Xoshiro(42))
    resample!(p2, smd; rng = Xoshiro(42))
    @test getp(sprob, smd.blocks[1].xs)(p1) == getp(sprob, smd.blocks[1].xs)(p2)
    @test getp(sprob, smd.blocks[1].xs)(p1) != X0
    # an explicit `rng` leaves the discretization's own stream untouched
    @test sdisc.rng == saved_rng
    @test getp(sprob, smd.blocks[1].xs)(sprob) == X0
end

@testset "unseeded discretizations draw distinct weights and points" begin
    d1 = PhysicsInformedNN(chain, StochasticTraining(50; bcs_points = 20))
    d2 = PhysicsInformedNN(chain, StochasticTraining(50; bcs_points = 20))
    p1 = discretize(pde_system, d1)
    p2 = discretize(pde_system, d2)
    @test p1.u0 != p2.u0
    @test getp(p1, pinn_metadata(p1).blocks[1].xs)(p1) !=
        getp(p2, pinn_metadata(p2).blocks[1].xs)(p2)
    Random.seed!(11)
    pa = discretize(pde_system, PhysicsInformedNN(chain, StochasticTraining(50; bcs_points = 20)))
    Random.seed!(11)
    pb = discretize(pde_system, PhysicsInformedNN(chain, StochasticTraining(50; bcs_points = 20)))
    @test pa.u0 == pb.u0
    @test getp(pa, pinn_metadata(pa).blocks[1].xs)(pa) ==
        getp(pb, pinn_metadata(pb).blocks[1].xs)(pb)
end

@testset "non-copyable rng seeds the owned streams once" begin
    ddisc = PhysicsInformedNN(chain, GridTraining(0.1); rng = RandomDevice())
    @test ddisc.rng !== ddisc.init_rng
    @test discretize(pde_system, ddisc).u0 == discretize(pde_system, ddisc).u0
    d2 = PhysicsInformedNN(chain, GridTraining(0.1); rng = RandomDevice())
    @test discretize(pde_system, d2).u0 != discretize(pde_system, ddisc).u0
end

@testset "owned generators preserve the RNG type ($(nameof(R)))" for R in
    (StableRNG, MersenneTwister)
    newdisc() = PhysicsInformedNN(chain, StochasticTraining(50; bcs_points = 20); rng = R(3))
    d = newdisc()
    @test d.rng isa R
    @test d.init_rng isa R
    @test d.rng !== d.init_rng
    p1 = discretize(pde_system, d)
    p2 = discretize(pde_system, newdisc())
    @test p1.u0 == p2.u0
    @test getp(p1, pinn_metadata(p1).blocks[1].xs)(p1) ==
        getp(p2, pinn_metadata(p2).blocks[1].xs)(p2)
end

struct MatrixOnlyRNG <: AbstractRNG
    inner::Xoshiro
end

Base.copy(rng::MatrixOnlyRNG) = MatrixOnlyRNG(copy(rng.inner))
Random.rand(rng::MatrixOnlyRNG, ::Type{Float32}, m::Int, n::Int) = rand(rng.inner, Float32, m, n)

struct Float32BatchRNG <: AbstractRNG
    inner::Xoshiro
end

Base.copy(rng::Float32BatchRNG) = Float32BatchRNG(copy(rng.inner))
Random.rand(rng::Float32BatchRNG, ::Type{Float32}, n::Int, dims::Int...) =
    rand(rng.inner, Float32, n, dims...)

function float32_stochastic_prob(rng)
    layer = Dense(2, 1; use_bias = false, init_weight = (rng, m, n) -> rand(rng, Float32, m, n))
    disc = PhysicsInformedNN(
        layer, StochasticTraining(16); rng, init_params = Float32[0.5, 0.25]
    )
    return discretize(pde_system, disc)
end

function pde_points(prob)
    block = first(pinn_metadata(prob).blocks)
    return getp(prob, block.xs)(prob)
end

@testset "matrix-only Float32 PINN RNG" begin
    source = MatrixOnlyRNG(Xoshiro(3))
    p1 = float32_stochastic_prob(source)
    p2 = float32_stochastic_prob(MatrixOnlyRNG(Xoshiro(3)))
    initial = copy(pde_points(p1))
    @test initial isa Matrix{Float32}
    @test size(initial) == (2, 16)
    @test all(isfinite, initial)
    @test pde_points(p2) == initial
    resample!(p1)
    resample!(p2)
    @test pde_points(p1) != initial
    @test pde_points(p1) == pde_points(p2)
    @test source.inner == Xoshiro(3)
end

@testset "Float32 batch PINN RNG across task world ages" begin
    points() = pde_points(float32_stochastic_prob(Float32BatchRNG(Xoshiro(3))))
    expected = points()
    ready, resume = Base.Event(), Base.Event()
    parked = @async begin
        notify(ready)
        wait(resume)
        points()
    end
    wait(ready)
    @eval Random.rand(rng::Float32BatchRNG, ::Type{Float64}, n::Int, dims::Int...) =
        rand(rng.inner, Float64, n, dims...)
    notify(resume)
    @test fetch(parked) == expected
    latest = Base.invokelatest(points)
    @test latest isa Matrix{Float32}
    @test size(latest) == (2, 16)
    @test all(isfinite, latest)
end

@testset "direct QMC sampling with a matrix-only RNG ($(typeof(sampler)))" for sampler in
    (LatinHypercubeSample(), RandomSample(), SobolSample(R = QuasiMonteCarlo.Shift()))
    block = first(md.blocks)
    lb, ub = block.bounds
    strategy = QuasiRandomTraining(block.npoints; sampling_alg = sampler)
    expected, actual = fetch(
        @async begin
            Random.seed!(42)
            expected = QuasiMonteCarlo.sample(block.npoints, lb, ub, sampler)
            Random.seed!(42)
            actual, weights = NeuralPDE.sample_points(strategy, block, MatrixOnlyRNG(Xoshiro(3)))
            expected, (actual, weights)
        end
    )
    @test actual == (expected, nothing)
end

struct RejectCopyRNG{Unsupported} <: AbstractRNG
    inner::Xoshiro
end

Random.rand(rng::RejectCopyRNG, ::Type{Float64}) = rand(rng.inner, Float64)
Base.copy(rng::RejectCopyRNG{true}) = throw(MethodError(copy, (rng,)))
Base.copy(::RejectCopyRNG{false}) = throw(ArgumentError("invalid copy state"))

@testset "owned generator copy failures" begin
    strategy = StochasticTraining(16)
    @test_throws ArgumentError("invalid copy state") PhysicsInformedNN(
        chain, strategy; rng = RejectCopyRNG{false}(Xoshiro(3))
    )
    source = RejectCopyRNG{true}(Xoshiro(3))
    expected = copy(source.inner)
    d = PhysicsInformedNN(chain, strategy; rng = source)
    for owned in (d.init_rng, d.rng)
        high, low = ntuple(_ -> floor(UInt64, ldexp(rand(expected), 32)), 2)
        @test owned == Xoshiro((high << 32) | low)
    end
    @test source.inner == expected
end

struct YieldingTraining <: NeuralPDE.AbstractTrainingStrategy end

NeuralPDE.collocation_count(::YieldingTraining, kind, ivpos, bounds, pinned) = 8
NeuralPDE.resamples(::YieldingTraining) = true

function NeuralPDE.sample_points(::YieldingTraining, block::NeuralPDE.ResidualBlock, rng)
    X = zeros(length(block.bounds[1]), block.npoints)
    for j in axes(X, 2)
        X[:, j] .= rand(rng, size(X, 1))
        yield()
    end
    return X, nothing
end

@testset "concurrent default sampling matches serial sampling" begin
    serial(f, probs) = map(f, probs)
    concurrent(f, probs) = fetch.([Threads.@spawn f(prob) for prob in probs])
    function resampled(prob)
        resample!(prob)
        return [copy(getp(prob, b.xs)(prob)) for b in pinn_metadata(prob).blocks]
    end
    function initial(prob)
        pmd = pinn_metadata(prob)
        op = NeuralPDE.operating_point(pmd, pmd.disc.rng)
        return [op[b.xs] for b in pmd.blocks]
    end
    function batches(draw, run)
        cdisc = PhysicsInformedNN(chain, YieldingTraining(); rng = Xoshiro(2))
        probs = [discretize(pde_system, cdisc) for _ in 1:4]
        return sort(run(draw, probs); by = x -> first(first(x))), cdisc.rng
    end
    for draw in (resampled, initial)
        @test batches(draw, concurrent) == batches(draw, serial)
    end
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
    for init in (Lux.initialparameters(Xoshiro(0), chain), ps, [ps])
        nprob = discretize(pde_system, PhysicsInformedNN(chain, GridTraining(0.1); init_params = init))
        @test nprob.u0 == collect(ps)
    end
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
