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
    sys = symbolic_discretize(pde_system, sdisc)
    prob_after = discretize(pde_system, sdisc)

    @test prob_after.u0 == prob_alone.u0
    amd = pinn_metadata(prob_alone)
    bmd = pinn_metadata(prob_after)
    @test getp(prob_after, bmd.blocks[1].xs)(prob_after) ==
        getp(prob_alone, amd.blocks[1].xs)(prob_alone)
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

@testset "seeded resample! drives randomized quasi-random sampling" begin
    qdisc = PhysicsInformedNN(
        chain, QuasiRandomTraining(50; bcs_points = 20, resampling = true);
        rng = Xoshiro(2)
    )
    qprob = discretize(pde_system, qdisc)
    qmd = pinn_metadata(qprob)
    X0 = copy(getp(qprob, qmd.blocks[1].xs)(qprob))
    p1 = copy(qprob.p)
    p2 = copy(qprob.p)
    resample!(p1, qmd; rng = Xoshiro(42))
    resample!(p2, qmd; rng = Xoshiro(42))
    X1 = getp(qprob, qmd.blocks[1].xs)(p1)
    @test X1 == getp(qprob, qmd.blocks[1].xs)(p2)
    @test X1 != X0
    # identically seeded discretizations draw identical initial QMC points
    qdisc2 = PhysicsInformedNN(
        chain, QuasiRandomTraining(50; bcs_points = 20, resampling = true);
        rng = Xoshiro(2)
    )
    qprob2 = discretize(pde_system, qdisc2)
    @test getp(qprob2, pinn_metadata(qprob2).blocks[1].xs)(qprob2) == X0
    # deterministic bases with R = NoRand() ignore `rng` and redraw the same points
    sdisc = PhysicsInformedNN(
        chain,
        QuasiRandomTraining(50; bcs_points = 20, sampling_alg = SobolSample());
        rng = Xoshiro(2)
    )
    sprob = discretize(pde_system, sdisc)
    smd = pinn_metadata(sprob)
    Xs = copy(getp(sprob, smd.blocks[1].xs)(sprob))
    resample!(sprob)
    @test getp(sprob, smd.blocks[1].xs)(sprob) == Xs
    # R-randomized Sobol (power-of-two counts) re-seeds alg.R.rng
    owen = SobolSample(R = OwenScramble(base = 2, pad = 32))
    odisc = PhysicsInformedNN(
        chain,
        QuasiRandomTraining(64; bcs_points = 32, sampling_alg = owen, resampling = true);
        rng = Xoshiro(2)
    )
    oprob = discretize(pde_system, odisc)
    omd = pinn_metadata(oprob)
    Xo0 = copy(getp(oprob, omd.blocks[1].xs)(oprob))
    op1 = copy(oprob.p)
    op2 = copy(oprob.p)
    resample!(op1, omd; rng = Xoshiro(42))
    resample!(op2, omd; rng = Xoshiro(42))
    Xo1 = getp(oprob, omd.blocks[1].xs)(op1)
    @test Xo1 == getp(oprob, omd.blocks[1].xs)(op2)
    @test Xo1 != Xo0
    odisc2 = PhysicsInformedNN(
        chain,
        QuasiRandomTraining(64; bcs_points = 32, sampling_alg = owen, resampling = true);
        rng = Xoshiro(2)
    )
    oprob2 = discretize(pde_system, odisc2)
    @test getp(oprob2, pinn_metadata(oprob2).blocks[1].xs)(oprob2) == Xo0
end

@testset "GridSample RNG ownership ($(typeof(sampler.R)))" for sampler in
    (GridSample(), GridSample(R = QuasiMonteCarlo.Shift()))
    strategy = QuasiRandomTraining(16; sampling_alg = sampler)
    function grid_draws(task_seed, pinn_seed, resample_seed)
        Random.seed!(task_seed)
        grid_prob = discretize(pde_system, PhysicsInformedNN(chain, strategy; rng = Xoshiro(pinn_seed)))
        read_points = getp(grid_prob, first(pinn_metadata(grid_prob).blocks).xs)
        initial_points = copy(read_points(grid_prob))
        task_state = copy(Random.default_rng())
        resample!(grid_prob; rng = Xoshiro(resample_seed))
        @test copy(Random.default_rng()) == task_state
        return initial_points, copy(read_points(grid_prob))
    end
    initial, resampled = grid_draws(10, 20, 30)
    other_initial, other_resampled = grid_draws(11, 20, 30)
    @test other_initial == initial
    @test other_resampled == resampled
    changed_initial, changed_resampled = grid_draws(10, 21, 31)
    @test changed_initial != initial
    @test changed_resampled != resampled
end

@testset "configured QMC RNG precedence" begin
    for make_sampler in (
            rng -> LatinHypercubeSample(; rng), rng -> RandomSample(; rng),
            rng -> RandomizedHaltonSample(; rng), rng -> SobolSample(R = QuasiMonteCarlo.Shift(; rng)),
        )
        @testset "$(nameof(typeof(make_sampler(Xoshiro(10)))))" begin
            sampler_rng = Xoshiro(10)
            expected_rng = copy(sampler_rng)
            make_disc(rng) = PhysicsInformedNN(
                chain, QuasiRandomTraining(16; sampling_alg = make_sampler(rng)); rng = Xoshiro(2)
            )
            qdisc = make_disc(sampler_rng)
            pinn_state = copy(qdisc.rng)
            qprob = discretize(pde_system, qdisc)
            qmd = pinn_metadata(qprob)
            read_points(block) = getp(qprob, block.xs)(qprob)
            function check_draws(rng)
                sampler = make_sampler(rng)
                for block in qmd.blocks
                    @test read_points(block) == QuasiMonteCarlo.sample(block.npoints, block.bounds..., sampler)
                end
            end
            check_draws(expected_rng)
            @test sampler_rng == expected_rng
            @test qdisc.rng == pinn_state
            other = discretize(pde_system, make_disc(Xoshiro(11)))
            other_block = first(pinn_metadata(other).blocks)
            @test read_points(first(qmd.blocks)) != getp(other, other_block.xs)(other)

            resample!(qprob)
            check_draws(expected_rng)
            @test sampler_rng == expected_rng
            @test qdisc.rng == pinn_state

            for _ in 1:2
                resample!(qprob; rng = Xoshiro(42))
                check_draws(Xoshiro(42))
                @test sampler_rng == expected_rng
                @test qdisc.rng == pinn_state
            end
        end
    end
end

struct PositionalSampler <: QuasiMonteCarlo.SamplingAlgorithm
    rng::Xoshiro
end

function QuasiMonteCarlo.sample(n::Integer, d::Integer, sampler::PositionalSampler, T = Float64)
    return rand(sampler.rng, T, d, n)
end

struct PositionalRandomizedSampler{R} <: QuasiMonteCarlo.SamplingAlgorithm
    R::R
end

function QuasiMonteCarlo.sample(
        n::Integer, d::Integer, sampler::PositionalRandomizedSampler, T = Float64
    )
    return QuasiMonteCarlo.sample(n, d, SobolSample(; sampler.R), T)
end

@testset "positional QMC sampler (nested randomization = $nested)" for nested in (false, true)
    make_sampler(rng) =
        nested ? PositionalRandomizedSampler(QuasiMonteCarlo.Shift(; rng)) : PositionalSampler(rng)
    sampler_rng = Xoshiro(10)
    qdisc = PhysicsInformedNN(
        chain, QuasiRandomTraining(16; sampling_alg = make_sampler(sampler_rng));
        rng = Xoshiro(2)
    )
    expected = make_sampler(copy(sampler_rng))
    qprob = discretize(pde_system, qdisc)
    qmd = pinn_metadata(qprob)
    for block in qmd.blocks
        X = QuasiMonteCarlo.sample(block.npoints, block.bounds..., expected)
        @test getp(qprob, block.xs)(qprob) == X
    end
    explicit_rng = Xoshiro(42)
    resample!(qprob.p, qmd; rng = explicit_rng)
    for block in qmd.blocks
        X = QuasiMonteCarlo.sample(block.npoints, block.bounds..., expected)
        @test getp(qprob, block.xs)(qprob) == X
    end
    @test explicit_rng == Xoshiro(42)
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

@testset "owned generators keep the algorithm of a reseedable rng ($(nameof(R)))" for R in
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

struct SeedDrawRNG{Draw, RejectSeed} <: AbstractRNG
    inner::Xoshiro
end

Base.copy(rng::R) where {R <: SeedDrawRNG} = R(copy(rng.inner))
Random.rand(rng::SeedDrawRNG{:scalar}) = rand(rng.inner)
Random.rand(rng::SeedDrawRNG{:uint}, ::Type{UInt64}) = rand(rng.inner, UInt64)
Random.rand(rng::SeedDrawRNG{:broken_scalar}) = rand(rng, Float64)
Random.rand(rng::SeedDrawRNG{:broken_uint}, ::Type{UInt64}) = rand(rng, UInt128)
Random.rand(rng::SeedDrawRNG, ::Type{Float32}, dims::Dims) = rand(rng.inner, Float32, dims)
function Random.rand(
        rng::Union{SeedDrawRNG{:scalar}, SeedDrawRNG{:uint}, SeedDrawRNG{:batch}},
        ::Type{Float64}, dims::Dims
    )
    return rand(rng.inner, Float64, dims)
end

function Random.rand!(rng::SeedDrawRNG{:broken_batch}, xs::Vector{Float64}, ::Type{Float64})
    return rand!(rng, xs, Random.Sampler(rng, Float64))
end

const Float64SeedSampler = typeof(Random.Sampler(SeedDrawRNG{:batch, false}, Float64, Val(1)))

function Random.rand(rng::SeedDrawRNG{:broken_sampler}, sp::Float64SeedSampler)
    return invoke(rand, Tuple{AbstractRNG, Float64SeedSampler}, rng, sp)
end

function Random.seed!(rng::SeedDrawRNG{:scalar, true}, seed::UInt64)
    rand(rng)
    throw(MethodError(Random.seed!, (rng, seed)))
end

@testset "owned generators support $draw seed draws (explicit rejection = $reject)" for
    (draw, reject) in ((:scalar, false), (:scalar, true), (:uint, false), (:batch, false))
    layer = Dense(2, 1; use_bias = false, init_weight = (rng, dims...) -> rand(rng, Float32, dims))
    R = SeedDrawRNG{draw, reject}
    source = R(Xoshiro(3))
    strategy = StochasticTraining(16)
    d = PhysicsInformedNN(layer, strategy; rng = source)
    @test d.init_rng isa R
    @test d.rng isa R
    @test d.init_rng !== d.rng
    @test d.rng !== source
    expected = Xoshiro(3)
    advance! = if draw === :uint
        rng -> rand(rng, UInt64)
    elseif draw === :batch
        rng -> rand(rng, Float64, 2)
    else
        rng -> (rand(rng), rand(rng))
    end
    advance!(expected)
    @test d.init_rng isa R && d.init_rng.inner == expected
    advance!(expected)
    @test d.rng isa R && d.rng.inner == expected
    p1 = discretize(pde_system, d)
    p2 = discretize(pde_system, d)
    fresh = discretize(pde_system, PhysicsInformedNN(layer, strategy; rng = R(Xoshiro(3))))
    @test length(p1.u0) == 2
    @test all(isfinite, p1.u0)
    @test p1.u0 == p2.u0 == fresh.u0
    xs(p) = getp(p, first(pinn_metadata(p).blocks).xs)(p)
    initial = copy(xs(p1))
    @test size(initial) == (2, 16)
    @test all(isfinite, initial)
    @test initial == xs(fresh)
    @test initial != xs(p2)
    resample!(p1.p, pinn_metadata(p1))
    @test xs(p1) != initial
end

@testset "Float32 batch-only PINN RNG" begin
    layer = Dense(2, 1; use_bias = false, init_weight = (rng, dims...) -> rand(rng, Float32, dims))
    function make_prob()
        rng = SeedDrawRNG{:float32_batch, false}(Xoshiro(3))
        d = PhysicsInformedNN(layer, StochasticTraining(16); rng, init_params = Float32[0.5, 0.25])
        return discretize(pde_system, d)
    end
    p1, p2 = make_prob(), make_prob()
    @test eltype(p1.u0) === Float32
    @test all(isfinite, p1.u0)
    @test p1.u0 == p2.u0
    xs(p) = getp(p, first(pinn_metadata(p).blocks).xs)(p)
    initial = copy(xs(p1))
    @test eltype(initial) === Float32
    @test size(initial) == (2, 16)
    @test all(isfinite, initial)
    @test initial == xs(p2)
    resample!(p1)
    resample!(p2)
    @test xs(p1) != initial
    @test xs(p1) == xs(p2)
end

@testset "Latin hypercube with a batch PINN RNG (configured = $configured)" for configured in (false, true)
    layer = Dense(2, 1; use_bias = false, init_weight = (rng, dims...) -> rand(rng, Float32, dims))
    function make_prob(sampler_rng)
        strategy = configured ?
            QuasiRandomTraining(16; sampling_alg = LatinHypercubeSample(; rng = sampler_rng)) :
            QuasiRandomTraining(16)
        rng = SeedDrawRNG{:scalar, false}(Xoshiro(3))
        return discretize(pde_system, PhysicsInformedNN(layer, strategy; rng))
    end
    sampler_rng = Xoshiro(10)
    expected_rng = copy(sampler_rng)
    p1, p2 = make_prob(sampler_rng), make_prob(copy(expected_rng))
    blocks = pinn_metadata(p1).blocks
    batches(p) = [copy(getp(p, b.xs)(p)) for b in pinn_metadata(p).blocks]
    expected_batches(rng) = [
        QuasiMonteCarlo.sample(b.npoints, b.bounds..., LatinHypercubeSample(; rng)) for b in blocks
    ]
    initial = batches(p1)
    @test all(X -> all(isfinite, X), initial)
    @test initial == batches(p2)
    if configured
        @test initial == expected_batches(expected_rng)
        @test sampler_rng == expected_rng
    end
    resample!(p1)
    resample!(p2)
    @test all(X -> all(isfinite, X), batches(p1))
    @test batches(p1) != initial
    @test batches(p1) == batches(p2)
    if configured
        @test batches(p1) == expected_batches(expected_rng)
        @test sampler_rng == expected_rng
    end
    resample!(p1; rng = Xoshiro(42))
    @test batches(p1) == expected_batches(Xoshiro(42))
    @test sampler_rng == expected_rng
    resample!(p1)
    resample!(p2)
    @test batches(p1) == batches(p2)
end

@testset "errors from implemented seed draws propagate ($draw)" for draw in
    (:broken_scalar, :broken_uint, :broken_sampler, :broken_batch)
    @test_throws MethodError PhysicsInformedNN(
        chain, StochasticTraining(16); rng = SeedDrawRNG{draw, false}(Xoshiro(3))
    )
end

struct RejectCopyRNG{Unsupported} <: AbstractRNG
    inner::Xoshiro
end

Random.rand(rng::RejectCopyRNG, ::Type{Float64}) = rand(rng.inner, Float64)
Base.copy(rng::RejectCopyRNG{true}) = throw(MethodError(copy, (rng,)))
Base.copy(::RejectCopyRNG{false}) = throw(ArgumentError("invalid copy state"))

struct RejectSeedRNG <: AbstractRNG
    inner::Xoshiro
end

Random.rand(rng::RejectSeedRNG, ::Type{Float64}) = rand(rng.inner, Float64)
Base.copy(rng::RejectSeedRNG) = RejectSeedRNG(copy(rng.inner))
Random.seed!(::RejectSeedRNG, ::UInt64) = throw(ArgumentError("invalid reseed state"))

@testset "owned generator capability failures" begin
    strategy = StochasticTraining(16)
    @test_throws ArgumentError("invalid reseed state") PhysicsInformedNN(
        chain, strategy; rng = RejectSeedRNG(Xoshiro(3))
    )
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

struct ForwardingSeedRNG <: AbstractRNG
    inner::Xoshiro
end

Random.rand(rng::ForwardingSeedRNG, ::Type{Float64}) = rand(rng.inner, Float64)
Base.copy(rng::ForwardingSeedRNG) = ForwardingSeedRNG(copy(rng.inner))
Random.seed!(rng::ForwardingSeedRNG, seed::UInt64) = Random.seed!(rng, Xoshiro(seed))

@testset "errors from a custom reseed implementation propagate" begin
    @test_throws MethodError PhysicsInformedNN(
        chain, StochasticTraining(16); rng = ForwardingSeedRNG(Xoshiro(3))
    )
end

struct HookSampler <: QuasiMonteCarlo.SamplingAlgorithm
    fraction::Base.RefValue{Float64}
end

hook_batch(block, fraction) =
    repeat(block.bounds[1] .+ fraction .* (block.bounds[2] .- block.bounds[1]), 1, block.npoints)

function NeuralPDE.sample_points(
        strategy::QuasiRandomTraining{HookSampler}, block::NeuralPDE.ResidualBlock, rng
    )
    return hook_batch(block, strategy.sampling_alg.fraction[]), nothing
end

@testset "custom sampler through the sample_points hook" begin
    fraction = Ref(0.25)
    strategy = QuasiRandomTraining(16; sampling_alg = HookSampler(fraction))
    hprob = discretize(pde_system, PhysicsInformedNN(chain, strategy))
    blocks = pinn_metadata(hprob).blocks
    check_batches() = for block in blocks
        @test getp(hprob, block.xs)(hprob) == hook_batch(block, fraction[])
    end
    check_batches()
    fraction[] = 0.5
    resample!(hprob)
    check_batches()
    fraction[] = 0.75
    resample!(hprob; rng = Xoshiro(42))
    check_batches()
end

struct SobolHookRNG <: AbstractRNG
    fraction::Float64
end

function NeuralPDE.sample_points(
        ::QuasiRandomTraining{<:SobolSample}, block::NeuralPDE.ResidualBlock, rng::SobolHookRNG
    )
    return hook_batch(block, rng.fraction), nothing
end

@testset "explicit rng reaches a specialized built-in sampler hook" begin
    strategy = QuasiRandomTraining(16; sampling_alg = SobolSample())
    hprob = discretize(pde_system, PhysicsInformedNN(chain, strategy; rng = Xoshiro(2)))
    rng = SobolHookRNG(0.25)
    resample!(hprob; rng)
    for block in pinn_metadata(hprob).blocks
        @test getp(hprob, block.xs)(hprob) == hook_batch(block, rng.fraction)
    end
end

struct LateHookRNG <: AbstractRNG
    inner::Xoshiro
end

function Random.rand(rng::LateHookRNG, ::Type{T}, dims::Dims) where {T}
    return rand(rng.inner, T, dims)
end

@testset "explicit QMC RNG uses the calling task's world age" begin
    sampler_rng = Xoshiro(10)
    strategy = QuasiRandomTraining(16; sampling_alg = RandomSample(; rng = sampler_rng))
    hprob = discretize(pde_system, PhysicsInformedNN(chain, strategy; rng = Xoshiro(2)))
    configured_state = copy(sampler_rng)
    blocks = pinn_metadata(hprob).blocks
    batches() = [copy(getp(hprob, b.xs)(hprob)) for b in blocks]
    expected_sampler = RandomSample(; rng = Xoshiro(42))
    expected = [QuasiMonteCarlo.sample(b.npoints, b.bounds..., expected_sampler) for b in blocks]
    rng = LateHookRNG(Xoshiro(42))
    ready, resume = Channel{Nothing}(0), Channel{Nothing}(0)
    parked = @async begin
        put!(ready, nothing)
        take!(resume)
        resample!(hprob; rng)
        (batches(), copy(sampler_rng))
    end
    take!(ready)
    @eval function NeuralPDE.sample_points(
            ::QuasiRandomTraining{<:RandomSample}, block::NeuralPDE.ResidualBlock, ::LateHookRNG
        )
        return hook_batch(block, 0.25), nothing
    end
    put!(resume, nothing)
    actual, state = fetch(parked)
    @test actual == expected
    @test state == configured_state
    Base.invokelatest(resample!, hprob; rng)
    @test batches() == [hook_batch(b, 0.25) for b in blocks]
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
