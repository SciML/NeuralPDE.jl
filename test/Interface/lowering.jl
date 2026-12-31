include(joinpath(@__DIR__, "..", "helpers", "pinn_setup.jl"))
using Boltz.Layers: PeriodicEmbedding
using ModelingToolkitBase: get_domain, get_ps, getdefault
using ModelingToolkitNeuralNets: get_network
using SymbolicIndexingInterface: getu, getp
using Zygote, ForwardDiff, Enzyme, LinearAlgebra, Statistics, ADTypes, ComponentArrays

struct CalibrationLayer <: Lux.AbstractLuxLayer end
Lux.initialstates(::AbstractRNG, ::CalibrationLayer) = (; bias = Float32[0.125])
(::CalibrationLayer)(x, p, ::NamedTuple{()}) = (x .+ 0.125f0, (;))
(::CalibrationLayer)(x, p, st::NamedTuple{(:bias,), Tuple{Vector{T}}}) where {T} =
    (x .+ st.bias, st)

struct ScratchLayer{T} <: Lux.AbstractLuxLayer
    buffer::Vector{T}
end
Lux.initialstates(::AbstractRNG, layer::ScratchLayer) =
    (; writer = layer.buffer, reader = layer.buffer)
function (::ScratchLayer)(x, p, st)
    st.writer[1] += 1
    return x .+ st.reader[1], st
end

struct TrainingFlagLayer{F} <: Lux.AbstractLuxLayer
    training::F
end
Lux.initialstates(::AbstractRNG, layer::TrainingFlagLayer) = (; layer.training)
function (layer::TrainingFlagLayer)(x, p, st)
    return (in_training_mode(layer.training, st.training) ? x .+ 1 : x), st
end
in_training_mode(::Bool, training) = training
in_training_mode(::Val, ::Val{training}) where {training} = training

struct ShiftedTrialMatrix{T} <: AbstractMatrix{T}
    values::Matrix{T}
end
Base.size(x::ShiftedTrialMatrix) = size(x.values)
Base.getindex(x::ShiftedTrialMatrix, i::Int, j::Int) = x.values[i, j]
Lux.apply(chain::Chain, x::ShiftedTrialMatrix, p, st) = Lux.apply(chain, x.values .+ 2, p, st)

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

@testset "initialized Lux state and intermediate metadata" begin
    @parameters s
    @variables v(..)
    @named field_system = PDESystem(
        [v(s) ~ s], [v(0.0) ~ 0.0], [s ∈ Interval(0.0, 1.0)], [s], [v(s)]
    )
    chain = Chain(
        PeriodicEmbedding([1], [2π]),
        WrappedFunction(x -> (x, nothing)),
        WrappedFunction(x -> (; data = first(x), mode = :inference)),
        WrappedFunction(x -> x.data),
        Dense(2, 1)
    )
    ps, st = Lux.setup(Xoshiro(4), chain)
    prob = discretize(
        field_system,
        PhysicsInformedNN(chain, GridTraining(0.25); init_params = ps, rng = Xoshiro(4))
    )
    net = only(pinn_metadata(prob).networks)
    model = get_network(getdefault(net.NN))
    @test eltype(prob.u0) == Float32
    @test isbits(model.st)
    @test eltype(model.st.layer_1.k) == Float32
    @test model.st.layer_1.idxs.val == st.layer_1.idxs.val
    X = Float32[0.25 0.5 0.75]
    st32 = merge(st, (; layer_1 = merge(st.layer_1, (; k = Float32.(st.layer_1.k)))))
    @test NeuralPDE.trial_function(net, prob.u0)(X) ≈ first(Lux.apply(chain, X, ps, st32))
    @test isfinite(prob.f(prob.u0, prob.p))
    @test prob.f.adtype isa AutoEnzyme
    g_default = Ref{typeof(prob.u0)}()
    solve(
        prob, Adam(0.001); maxiters = 1, callback = function (state, l)
            g_default[] = copy(state.grad)
            return false
        end
    )
    @test g_default[] ≈ ForwardDiff.gradient(w -> prob.f(w, prob.p), prob.u0)

    rnn = Chain(RNNCell(1 => 1, identity), WrappedFunction(first))
    rprob = discretize(field_system, PhysicsInformedNN(rnn, GridTraining(0.25); rng = Xoshiro(5)))
    rnet = only(pinn_metadata(rprob).networks)
    rps, rst = Lux.setup(Xoshiro(5), rnn)
    phi = NeuralPDE.trial_function(rnet, rprob.u0)
    X64 = Float64.(X)
    @test phi(X64) ≈ first(Lux.apply(rnn, X64, ComponentArray{Float64}(rps), rst))
end

@testset "nonperiodic vector state keeps its Lux dispatch" begin
    @parameters s
    @variables v(..)
    @named calibration_system = PDESystem(
        [v(s) ~ s], [], [s ∈ Interval(0.0, 1.0)], [s], [v(s)]
    )
    chain = Chain(CalibrationLayer(), Dense(1 => 1))
    prob = discretize(
        calibration_system,
        PhysicsInformedNN(chain, GridTraining(0.25); init_params = [2.0, 0.125], rng = Xoshiro(1))
    )
    net = only(pinn_metadata(prob).networks)
    model = get_network(getdefault(net.NN))
    @test model.st.layer_1.bias isa Vector{Float64}
    phi = NeuralPDE.trial_function(net, prob.u0)
    @test phi([0.25 1.0]) ≈ [0.875 2.375]
    @test prob.f(prob.u0, prob.p) ≈ 0.890625
end

@testset "fixed Lux inference state" begin
    @parameters s
    @variables v(..)
    @named field_system = PDESystem(
        [v(s) ~ s], [], [s ∈ Interval(0.0, 1.0)], [s], [v(s)]
    )
    X = [0.25 0.5]

    @testset "mutable state is local to each evaluation ($T)" for T in (Float32, Float64)
        buffer = Float32[0]
        chain = Chain(ScratchLayer(buffer), Dense(1 => 1))
        disc = PhysicsInformedNN(chain, GridTraining(0.25); init_params = T[1, 0], rng = Xoshiro(1))
        prob = discretize(field_system, disc)
        phi = NeuralPDE.trial_function(only(pinn_metadata(prob).networks), prob.u0)
        points = T.(X)
        @test phi(points) == points .+ 1
        @test [prob.f(prob.u0, prob.p) for _ in 1:3] == [1, 1, 1]
        @test phi(points) == points .+ 1
        @test buffer == [0]
        buffer[1] = 8
        @test phi(points) == points .+ 1
    end

    @testset "training flag $(typeof(training))" for (training, inference) in (
            (true, false), (Val(true), Val(false)),
        )
        chain = Chain(TrainingFlagLayer(training), Dense(1 => 1))
        ps, st = Lux.setup(Xoshiro(1), chain)
        ps = ComponentArray{Float64}(ps)
        ps.layer_2.weight .= 1
        ps.layer_2.bias .= 0
        inference_state = merge(st, (; layer_1 = (; training = inference)))
        disc = PhysicsInformedNN(chain, GridTraining(0.25); init_params = ps, rng = Xoshiro(1))
        prob = discretize(field_system, disc)
        md = pinn_metadata(prob)
        phi = NeuralPDE.trial_function(only(md.networks), prob.u0)
        points = getp(prob, only(md.blocks).xs)(prob)
        expected = first(Lux.apply(chain, points, ps, inference_state))
        @test prob.f(prob.u0, prob.p) == mean(abs2, expected .- points)
        @test phi(X) == first(Lux.apply(chain, X, ps, inference_state))
    end

    @testset "custom chain input dispatch" begin
        chain = Chain(CalibrationLayer(), Dense(1 => 1))
        ps, st = Lux.setup(Xoshiro(1), chain)
        ps = ComponentArray{Float64}(ps)
        ps.layer_2.weight .= 1
        ps.layer_2.bias .= 0
        disc = PhysicsInformedNN(chain, GridTraining(0.25); init_params = ps, rng = Xoshiro(1))
        prob = discretize(field_system, disc)
        phi = NeuralPDE.trial_function(only(pinn_metadata(prob).networks), prob.u0)
        @test phi(X) == first(Lux.apply(chain, X, ps, st))
        input = ShiftedTrialMatrix(X)
        @test phi(input) == first(Lux.apply(chain, input, ps, st))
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
    # value results when the domain of `2x` is declared explicitly or synthesized.
    @parameters y
    chain_xy = Chain(Dense(2, 1))
    init_xy = [3.0, 5.0, 0.0]
    xy_domains = [x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    @testset "Dx(u(0, 2x)) with $label domains" for (label, doms) in [
            ("synthesized", xy_domains),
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

    # `2x` and the integration variable `τ` are synthesized for the discretization only.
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
        # The discretization-local system keeps the name and parameters, and only gains
        # the synthesized entries.
        local_sys = pinn_metadata(discretize(sys, disc)).pdesys
        @test getfield(local_sys, :name) === getfield(sys, :name)
        @test isequal(get_ps(local_sys), get_ps(sys))
        @test length(get_domain(local_sys)) > length(saved)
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
