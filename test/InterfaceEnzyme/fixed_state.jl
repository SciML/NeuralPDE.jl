include(joinpath(@__DIR__, "..", "helpers", "pinn_setup.jl"))
using ComponentArrays, ForwardDiff
using ADTypes: AutoEnzyme
import LuxCore
import ModelingToolkitNeuralNets
using ModelingToolkitBase: getdefault
using SymbolicIndexingInterface: getp
using Boltz.Layers: PeriodicEmbedding

mutable struct ParameterDrawRNG <: AbstractRNG
    draws::Int
end

Random.rand(rng::ParameterDrawRNG, ::Type{Float64}) = Float64(rng.draws += 1)

struct DrawInitLayer{stateful} <: LuxCore.AbstractLuxLayer end
LuxCore.initialparameters(rng::AbstractRNG, ::DrawInitLayer) = (; weight = rand(rng, Float64))
LuxCore.initialstates(::AbstractRNG, ::DrawInitLayer{false}) = NamedTuple()
LuxCore.initialstates(rng::AbstractRNG, ::DrawInitLayer{true}) = (; offset = rand(rng, Float64))
function (::DrawInitLayer)(x, ps, st)
    return ps.weight .* x .+ get(st, :offset, 0.0), st
end

struct RefCacheLayer{F, V} <: LuxCore.AbstractLuxLayer
    new_cache::F
    values::V
end

LuxCore.initialparameters(::AbstractRNG, ::RefCacheLayer) = (; weight = fill(0.8, 1, 1))
function LuxCore.initialstates(::AbstractRNG, l::RefCacheLayer)
    cache = l.new_cache()
    return (; primary = cache, mirror = cache)
end
function (l::RefCacheLayer)(x, ps, st)
    initial = copy(first(l.values))
    st.primary[] = initial
    @assert st.mirror[] == initial
    st.mirror[] = copy(last(l.values))
    return ps.weight * x .+ st.primary[], st
end

struct ClearingCacheLayer <: LuxCore.AbstractLuxLayer end
LuxCore.initialparameters(::AbstractRNG, ::ClearingCacheLayer) = (; weight = fill(0.8, 1, 1))
function LuxCore.initialstates(::AbstractRNG, ::ClearingCacheLayer)
    cache = Ref{Union{Nothing, Vector{Float32}}}(Float32[0.5])
    return (; primary = cache, mirror = cache)
end
function (::ClearingCacheLayer)(x, ps, st)
    cached = st.primary[]
    st.mirror[] = nothing
    @assert st.primary[] === nothing
    st.primary[] = cached
    return ps.weight * x .+ first(cached), st
end

struct CounterStateLayer <: LuxCore.AbstractLuxLayer end
LuxCore.initialparameters(::AbstractRNG, ::CounterStateLayer) = (; weight = fill(0.8, 1, 1))
LuxCore.initialstates(::AbstractRNG, ::CounterStateLayer) = (; counter = Ref(0.0))
function (::CounterStateLayer)(x, ps, st)
    st.counter[] += 1
    return ps.weight * x .+ st.counter[], st
end

struct AliasStateLayer <: LuxCore.AbstractLuxLayer end
LuxCore.initialparameters(::AbstractRNG, ::AliasStateLayer) = NamedTuple()
function LuxCore.initialstates(::AbstractRNG, ::AliasStateLayer)
    a = [0.0]
    return (; counter = a, mirror = a)
end
function (::AliasStateLayer)(x, ps, st)
    st.counter[1] += 1
    return x .+ st.mirror, st
end

struct NestedAliasStateLayer{T, F} <: LuxCore.AbstractLuxLayer
    mirror::F
end
NestedAliasStateLayer(::Type{T}, mirror) where {T} = NestedAliasStateLayer{T, typeof(mirror)}(mirror)
LuxCore.initialparameters(::AbstractRNG, ::NestedAliasStateLayer) = (; weight = fill(0.8, 1, 1))
function LuxCore.initialstates(::AbstractRNG, l::NestedAliasStateLayer{T}) where {T}
    counter = T[0]
    return (; counter, mirror = l.mirror(counter))
end
alias_buffer(x::AbstractArray{<:AbstractFloat}) = x
alias_buffer(x::Ref{<:AbstractFloat}) = x
alias_buffer(x::Ref) = alias_buffer(x[])
alias_buffer(x) = alias_buffer(only(x))
function alias_matches(counter, mirror)
    increment_alias!(alias_buffer(mirror))
    aliased = counter[1] == 1
    reset_alias!(alias_buffer(mirror))
    return aliased
end
increment_alias!(buffer) = (buffer[1] += 1)
increment_alias!(buffer::Ref) = (buffer[] += 1)
reset_alias!(buffer) = (buffer[1] = 0)
reset_alias!(buffer::Ref) = (buffer[] = 0)
function (::NestedAliasStateLayer)(x, ps, st)
    mirror = alias_buffer(st.mirror)
    increment_alias!(mirror)
    return ps.weight * x .+ st.counter, st
end

struct EmptyCacheLayer{T} <: LuxCore.AbstractLuxLayer
    cache::T
end
LuxCore.initialparameters(::AbstractRNG, ::EmptyCacheLayer) = (; weight = fill(0.8, 1, 1))
LuxCore.initialstates(::AbstractRNG, l::EmptyCacheLayer) = (; cache = l.cache)
function (::EmptyCacheLayer)(x, ps, st)
    @assert st.cache === nothing || isempty(st.cache)
    return ps.weight * x, st
end

# Setup draws a state value, then stores a replica of the setup RNG (the live task-local
# handle for `Random.default_rng()`). Every evaluation draws from the stored RNG.
struct RNGStateLayer <: LuxCore.AbstractLuxLayer end
LuxCore.initialparameters(::AbstractRNG, ::RNGStateLayer) = (; weight = fill(0.8, 1, 1))
function LuxCore.initialstates(rng::AbstractRNG, ::RNGStateLayer)
    return (; offset = rand(rng, Float64), rng = LuxCore.replicate(rng))
end
function (::RNGStateLayer)(x, ps, st)
    return ps.weight * x .+ (st.offset + rand(st.rng, Float64)), st
end

# Two fields alias the same RNG, so the draws of one advance the other.
struct AliasRNGLayer <: LuxCore.AbstractLuxLayer end
LuxCore.initialparameters(::AbstractRNG, ::AliasRNGLayer) = (; weight = fill(0.8, 1, 1))
function LuxCore.initialstates(rng::AbstractRNG, ::AliasRNGLayer)
    shared = LuxCore.replicate(rng)
    return (; primary = shared, mirror = shared)
end
function (::AliasRNGLayer)(x, ps, st)
    first_draw = rand(st.primary, Float64)
    return ps.weight * x .+ (first_draw - rand(st.mirror, Float64)), st
end

pack_with_nothing(x) = (x, nothing)
pack_named(x) = (; data = x, mode = :inference)
unpack_named(packed) = packed.data

function fixed_state_default_gradient(prob)
    gradient = Ref{Vector{eltype(prob.u0)}}()
    solve(
        prob, Adam(0.001); maxiters = 1, callback = function (state, loss)
            gradient[] = copy(state.grad)
            return false
        end
    )
    return gradient[]
end

@testset "fixed Lux state contracts" begin
    @parameters s
    @variables v(..)
    @named field_system = PDESystem(
        [v(s) ~ s], [v(0.0) ~ 0.0], [s ∈ Interval(0.0, 1.0)], [s], [v(s)]
    )

    @testset "stateless RandomDevice" begin
        chain = Chain(Dense(1, 4, tanh), Dense(4, 1))
        prob = discretize(
            field_system, PhysicsInformedNN(chain, GridTraining(0.25); rng = RandomDevice())
        )
        @test isfinite(prob.f(prob.u0, prob.p))
        phi = NeuralPDE.trial_function(only(pinn_metadata(prob).networks), prob.u0)
        ps, st = LuxCore.setup(Xoshiro(1), chain)
        ps = ComponentArray(prob.u0, getaxes(ComponentArray(ps)))
        X = [0.25 0.75]
        @test phi(X) ≈ first(chain(X, ps, st))
        @test !(NeuralPDE.with_fixed_state(chain, Xoshiro(1), Float64) isa NeuralPDE.FixedStateLayer)
    end

    @testset "non-copyable RNG with stateful = $stateful" for stateful in (false, true)
        chain = Chain(DrawInitLayer{stateful}())
        rng = ParameterDrawRNG(0)
        @test !applicable(copy, rng)
        prob = discretize(
            field_system, PhysicsInformedNN(chain, GridTraining(0.25); rng)
        )
        @test rng.draws == 1 + stateful
        @test prob.u0 == [1.0]
        phi = NeuralPDE.trial_function(only(pinn_metadata(prob).networks), prob.u0)
        X = [0.25 0.75]
        @test phi(X) == X .+ (stateful ? 2.0 : 0.0)
    end

    @testset "shared initialization and collocation RNG" begin
        @variables z(..)
        @named system = PDESystem(
            [v(s) ~ s, z(s) ~ s], [v(0.0) ~ 0.0, z(0.0) ~ 0.0],
            [s ∈ Interval(0.0, 1.0)], [s], [v(s), z(s)]
        )
        chains = [Chain(DrawInitLayer{true}()) for _ in 1:2]
        prob = discretize(
            system, PhysicsInformedNN(chains, StochasticTraining(4); rng = Xoshiro(5))
        )
        md = pinn_metadata(prob)
        ref_rng = Xoshiro(5)
        (ps1, st1), (ps2, st2) = [LuxCore.setup(ref_rng, chain) for chain in chains]
        models = [ModelingToolkitNeuralNets.get_network(getdefault(net.NN)) for net in md.networks]
        @test prob.u0 == [ps1.layer_1.weight, ps2.layer_1.weight]
        @test (models[1].st, models[2].st) == (st1, st2)
        @test models[1].st != models[2].st
        @test prob.u0[2] != models[1].st.layer_1.offset
        for block in md.blocks[1:2]
            xs = getp(prob, block.xs)(prob)
            @test xs == rand(ref_rng, Float64, 1, 4)
            @test all(model -> model.st.layer_1.offset ∉ xs, models)
        end
    end

    @testset "inference field batching: $layer" for layer in (Dropout(0.5), BatchNorm(8))
        chain = Chain(; input = Dense(1, 8, tanh), training = layer, output = Dense(8, 1))
        prob = discretize(
            field_system, PhysicsInformedNN(chain, GridTraining(0.25); rng = Xoshiro(77))
        )
        net = only(pinn_metadata(prob).networks)
        phi = NeuralPDE.trial_function(net, prob.u0)
        model = ModelingToolkitNeuralNets.get_network(getdefault(net.NN))
        ps, st = LuxCore.setup(Xoshiro(77), chain)
        ps = ComponentArray{Float64}(ps)
        st = LuxCore.testmode(st)
        stored = model.st.training
        initial_state = deepcopy(stored)
        X = [0.1 0.7 0.4 0.7]
        expected = first(chain(X, ps, st))
        @test phi(X) == expected
        @test stored.training === Val(false)
        if layer isa BatchNorm
            @test stored.running_mean == st.training.running_mean
            @test stored.running_var == st.training.running_var
        end
        @test phi(fill(0.7, 1, 8)) ≈ fill(only(phi(fill(0.7, 1, 1))), 1, 8)
        for i in axes(X, 2)
            @test phi(X[:, i:i]) ≈ expected[:, i:i]
        end
        loss = prob.f(prob.u0, prob.p)
        @test isfinite(loss)
        @test prob.f(prob.u0, prob.p) == loss
        @test fixed_state_default_gradient(prob) ≈
            ForwardDiff.gradient(w -> prob.f(w, prob.p), prob.u0) rtol = 1.0e-6
        @test model.st.training == initial_state
        @test phi(X) ≈ expected
    end

    @testset "typed cache aliases: $values" for (new_cache, values) in (
            (() -> Ref{Union{Nothing, Float64}}(nothing), (1.0, 2.0)),
            (() -> Ref{Vector{Float64}}(), ([1.0], [2.0])),
        )
        chain = Chain(RefCacheLayer(new_cache, values))
        prob = discretize(
            field_system, PhysicsInformedNN(chain, GridTraining(0.25); rng = Xoshiro(77))
        )
        net = only(pinn_metadata(prob).networks)
        model = ModelingToolkitNeuralNets.get_network(getdefault(net.NN))
        stored = model.st.layer_1
        phi = NeuralPDE.trial_function(net, prob.u0)
        X = [0.25 0.75]
        ps, st = LuxCore.setup(Xoshiro(77), chain)
        was_assigned = isassigned(st.layer_1.primary)
        expected = first(chain(X, ps, st))
        @test expected ≈ 0.8 .* X .+ last(values)
        @test phi(X) == expected
        @test phi(X) == expected
        @test stored.primary === stored.mirror
        @test eltype(stored.primary) === eltype(st.layer_1.primary)
        @test isassigned(stored.primary) == was_assigned
        if was_assigned
            @test stored.primary[] === nothing
        end
    end

    @testset "union cache cleared through aliases" begin
        chain = Chain(ClearingCacheLayer())
        prob = discretize(
            field_system, PhysicsInformedNN(chain, GridTraining(0.25); rng = Xoshiro(77))
        )
        @test eltype(prob.u0) == Float64
        net = only(pinn_metadata(prob).networks)
        model = ModelingToolkitNeuralNets.get_network(getdefault(net.NN))
        stored = model.st.layer_1
        buffer = stored.primary[]
        @test stored.primary === stored.mirror
        @test stored.mirror[] === buffer
        @test buffer == [0.5]
        @test Nothing <: eltype(stored.primary)
        @test Vector{Float32} <: eltype(stored.primary)
        @test Vector{Float64} <: eltype(stored.primary)
        fresh = NeuralPDE.fresh_state(model).layer_1
        @test fresh.primary === fresh.mirror
        @test fresh.primary[] == [0.5]
        @test fresh.primary[] !== buffer
        fresh.primary[] = nothing
        @test fresh.mirror[] === nothing
        f32 = Float32[1.5]
        fresh.mirror[] = f32
        @test fresh.primary[] === f32
        f64 = [2.5]
        fresh.primary[] = f64
        @test fresh.mirror[] === f64
        fresh.mirror[] = nothing
        @test fresh.primary[] === nothing
        phi = NeuralPDE.trial_function(net, prob.u0)
        X = [0.25 0.75]
        ps, st = LuxCore.setup(Xoshiro(77), chain)
        expected = first(chain(X, ps, st))
        @test expected ≈ 0.8 .* X .+ 0.5
        @test phi(X) == expected
        @test phi(X) == expected
        @test stored.primary[] === buffer
        @test stored.mirror[] === buffer
        @test buffer == [0.5]
    end

    @testset "mixed-precision lazy cache: $Cache" for Cache in (
            Vector{Float32}, Union{Nothing, Vector{Float32}},
        )
        new_cache = () -> Nothing <: Cache ? Ref{Cache}(nothing) : Ref{Cache}()
        values = ([0.5], [1 / 3])
        chain = Chain(RefCacheLayer(new_cache, values))
        prob = discretize(
            field_system, PhysicsInformedNN(chain, GridTraining(0.25); rng = Xoshiro(77))
        )
        net = only(pinn_metadata(prob).networks)
        model = ModelingToolkitNeuralNets.get_network(getdefault(net.NN))
        stored = model.st.layer_1
        fresh = NeuralPDE.fresh_state(model).layer_1
        @test stored.primary === stored.mirror
        @test fresh.primary === fresh.mirror
        @test fresh.primary !== stored.primary
        @test Vector{Float64} <: eltype(stored.primary)
        @test isassigned(stored.primary) == isassigned(new_cache())
        @test isassigned(fresh.primary) == isassigned(stored.primary)
        phi = NeuralPDE.trial_function(net, prob.u0)
        @test only(phi(zeros(1, 1))) == 1 / 3
        if Cache === Vector{Float32}
            @test eltype(fresh.primary) === Vector{Float64}
            @test fixed_state_default_gradient(prob) ≈
                ForwardDiff.gradient(w -> prob.f(w, prob.p), prob.u0)
            @test !isassigned(stored.primary)
        else
            @test stored.primary[] === nothing
        end
    end

    @testset "isolated Ref state" begin
        prob = discretize(
            field_system,
            PhysicsInformedNN(Chain(CounterStateLayer()), GridTraining(0.25); rng = Xoshiro(77))
        )
        md = pinn_metadata(prob)
        net = only(md.networks)
        model = ModelingToolkitNeuralNets.get_network(getdefault(net.NN))
        phi = NeuralPDE.trial_function(net, prob.u0)
        X = [0.1 0.7 0.4]
        expected = 0.8 .* X .+ 1
        @test phi(X) ≈ expected
        @test phi(X) ≈ expected
        xs = vec(getp(prob, md.blocks[1].xs)(prob))
        residual = (0.8 - 1) .* xs .+ 1
        loss = sum(abs2, residual) / length(xs) + 1
        gradient = [2sum(residual .* xs) / length(xs)]
        @test prob.f(prob.u0, prob.p) ≈ loss
        @test prob.f(prob.u0, prob.p) ≈ loss
        @test ForwardDiff.gradient(w -> prob.f(w, prob.p), prob.u0) ≈ gradient
        @test fixed_state_default_gradient(prob) ≈ gradient
        @test model.st.layer_1.counter[] == 0
        @test phi(X) ≈ expected
        @test prob.f(prob.u0, prob.p) ≈ loss
    end

    @testset "required empty cache: $(typeof(cache))" for cache in (
            nothing, Float64[], Vector{Float32}[], Matrix{Ref{Float64}}(undef, 0, 2),
            (), NamedTuple(),
        )
        chain = Chain(EmptyCacheLayer(cache))
        @test NeuralPDE.with_fixed_state(chain, Xoshiro(77), Float64) isa NeuralPDE.FixedStateLayer
        prob = discretize(
            field_system, PhysicsInformedNN(chain, GridTraining(0.25); rng = Xoshiro(77))
        )
        md = pinn_metadata(prob)
        net = only(md.networks)
        model = ModelingToolkitNeuralNets.get_network(getdefault(net.NN))
        @test typeof(model.st.layer_1.cache) === typeof(cache)
        fresh = NeuralPDE.fresh_state(model).layer_1.cache
        @test typeof(fresh) === typeof(cache)
        if cache isa AbstractArray
            @test size(fresh) == size(cache)
            @test fresh !== model.st.layer_1.cache
        end
        phi = NeuralPDE.trial_function(net, prob.u0)
        X = [0.25 0.75]
        @test phi(X) ≈ 0.8 .* X
        xs = vec(getp(prob, md.blocks[1].xs)(prob))
        @test prob.f(prob.u0, prob.p) ≈ (0.8 - 1)^2 * sum(abs2, xs) / length(xs)
        gradient = [2(0.8 - 1) * sum(abs2, xs) / length(xs)]
        @test fixed_state_default_gradient(prob) ≈ gradient
        @test ForwardDiff.gradient(w -> prob.f(w, prob.p), prob.u0) ≈ gradient
    end

    @testset "aliased state buffers" begin
        chain = Chain(AliasStateLayer())
        prob = discretize(
            field_system, PhysicsInformedNN(chain, GridTraining(0.25); rng = Xoshiro(77))
        )
        md = pinn_metadata(prob)
        net = only(md.networks)
        model = ModelingToolkitNeuralNets.get_network(getdefault(net.NN))
        stored = model.st.layer_1
        @test stored.counter === stored.mirror
        @test stored.counter == [0.0]
        wrapper = getdefault(net.NN)
        X = fill(0.25, 1, 1)
        @test wrapper(X, Float64[]) ≈ fill(1.25, 1, 1)
        @test wrapper(X, Float64[]) ≈ fill(1.25, 1, 1)
        @test stored.counter === stored.mirror
        @test stored.counter == [0.0]
        @test model.st.layer_1.counter == [0.0]
    end

    @testset "nested aliases: $T, $mirror" for T in (Float32, Float64),
            mirror in (identity, Ref, a -> [a], a -> (Ref(a),), a -> view(a, :), a -> Ref(a, 1))
        chain = Chain(NestedAliasStateLayer(T, mirror))
        prob = discretize(
            field_system, PhysicsInformedNN(chain, GridTraining(0.25); rng = Xoshiro(77))
        )
        md = pinn_metadata(prob)
        net = only(md.networks)
        model = ModelingToolkitNeuralNets.get_network(getdefault(net.NN))
        stored = model.st.layer_1
        @test eltype(stored.counter) == Float64
        @test alias_matches(stored.counter, stored.mirror)
        fresh = NeuralPDE.fresh_state(model).layer_1
        @test alias_matches(fresh.counter, fresh.mirror)
        @test fresh.counter !== stored.counter
        phi = NeuralPDE.trial_function(net, prob.u0)
        X = [0.1 0.7 0.4 0.7]
        expected = 0.8 .* X .+ 1
        ps, st = LuxCore.setup(Xoshiro(77), chain)
        @test first(chain(X, ps, st)) ≈ expected
        @test phi(X) ≈ expected
        @test phi(X) ≈ expected
        @test phi(X) ≈ hcat((phi(X[:, i:i]) for i in axes(X, 2))...)
        xs = vec(getp(prob, md.blocks[1].xs)(prob))
        residual = (0.8 - 1) .* xs .+ 1
        loss = sum(abs2, residual) / length(xs) + 1
        gradient = [2sum(residual .* xs) / length(xs)]
        @test prob.f(prob.u0, prob.p) ≈ loss
        @test ForwardDiff.gradient(w -> prob.f(w, prob.p), prob.u0) ≈ gradient
        @test fixed_state_default_gradient(prob) ≈ gradient
        @test alias_matches(stored.counter, stored.mirror)
        @test stored.counter == [0.0]
        @test phi(X) ≈ expected
    end

    @testset "periodic analytic field and gradients" begin
        Ds = Differential(s)
        @named periodic_system = PDESystem(
            [Ds(v(s)) ~ cos(s)], [v(0.0) ~ 0.0], [s ∈ Interval(0.0, 2π)], [s], [v(s)]
        )
        chain = Chain(PeriodicEmbedding([1], [2π]), Dense(2, 1))
        ps, _ = LuxCore.setup(Xoshiro(77), chain)
        ps = ComponentArray{Float64}(ps)
        a, b, c = 0.8, 0.3, -0.2
        ps.layer_2.weight .= [a b]
        ps.layer_2.bias .= c
        prob = discretize(
            periodic_system,
            PhysicsInformedNN(
                chain, GridTraining(0.25); init_params = ps,
                rng = Xoshiro(77), derivative = EnzymeForwardDerivative()
            )
        )
        md = pinn_metadata(prob)
        phi = NeuralPDE.trial_function(only(md.networks), prob.u0)
        X = reshape(collect(range(0.0, 2π; length = 101)), 1, :)
        @test phi(X) ≈ a .* sin.(X) .+ b .* cos.(X) .+ c
        xs = vec(getp(prob, md.blocks[1].xs)(prob))
        residual = (a - 1) .* cos.(xs) .- b .* sin.(xs)
        loss = sum(abs2, residual) / length(xs) + (b + c)^2
        gradient = [
            2sum(residual .* cos.(xs)) / length(xs),
            -2sum(residual .* sin.(xs)) / length(xs) + 2(b + c), 2(b + c),
        ]
        @test prob.f(prob.u0, prob.p) ≈ loss
        @test ForwardDiff.gradient(w -> prob.f(w, prob.p), prob.u0) ≈ gradient
        @test fixed_state_default_gradient(prob) ≈ gradient
    end

    @testset "stateful multiple branches" begin
        Ds = Differential(s)
        @named system = PDESystem(
            [Ds(v(s)) ~ cos(s)], [v(0.0) ~ 0.0], [s ∈ Interval(0.0, 1.0)], [s], [v(s)]
        )
        periodic = Chain(PeriodicEmbedding([1], [2π]), Dense(2, 1))
        reduce_branches = Parallel(+, NoOpLayer(), NoOpLayer())
        chains = (
            SkipConnection(periodic, +),
            Parallel(+, periodic, Dense(1, 1)),
            BranchLayer(periodic, Dense(1, 1); fusion = reduce_branches),
            PairwiseFusion(+, periodic, Dense(1, 1)),
            Maxout(periodic, Dense(1, 1)),
        )
        @testset "$(nameof(typeof(chain))) with $(nameof(typeof(derivative)))" for chain in chains,
                derivative in (FiniteDifferenceDerivative(), EnzymeForwardDerivative())
            prob = discretize(
                system, PhysicsInformedNN(chain, GridTraining(0.25); rng = Xoshiro(77), derivative)
            )
            net = only(pinn_metadata(prob).networks)
            model = ModelingToolkitNeuralNets.get_network(getdefault(net.NN))
            branch_states = chain isa BranchLayer ? model.st.layers : model.st
            periodic_state = chain isa SkipConnection ? branch_states : branch_states.layer_1
            frequencies = periodic_state.layer_1.k
            initial_frequencies = copy(frequencies)
            @test prob.f.adtype isa AutoEnzyme
            X = [0.1 0.7 0.4 0.7]
            ps, st = LuxCore.setup(Xoshiro(77), chain)
            expected = first(chain(X, ComponentArray{Float64}(ps), LuxCore.testmode(st)))
            phi = NeuralPDE.trial_function(net, prob.u0)
            @test phi(X) ≈ expected
            @test hcat((phi(X[:, i:i]) for i in axes(X, 2))...) ≈ expected
            @test fixed_state_default_gradient(prob) ≈
                ForwardDiff.gradient(w -> prob.f(w, prob.p), prob.u0) rtol = 1.0e-6
            @test phi(X) ≈ expected
            @test frequencies == initial_frequencies
        end
    end

    @testset "default-RNG state is a fixed snapshot" begin
        @variables z(..)
        @named system = PDESystem(
            [v(s) ~ s, z(s) ~ s], [v(0.0) ~ 0.0, z(0.0) ~ 0.0],
            [s ∈ Interval(0.0, 1.0)], [s], [v(s), z(s)]
        )
        chains = [Chain(RNGStateLayer()) for _ in 1:2]
        seed = 31
        Random.seed!(seed)
        prob = discretize(system, PhysicsInformedNN(chains, StochasticTraining(4)))
        md = pinn_metadata(prob)
        models = [ModelingToolkitNeuralNets.get_network(getdefault(net.NN)) for net in md.networks]
        stored = [model.st.layer_1 for model in models]

        # Setup draws from the supplied RNG sequentially. Each stored RNG is the stream
        # position at which its own setup returned, and collocation sampling follows both.
        Random.seed!(seed)
        rng = Random.default_rng()
        setups = map(chains) do chain
            _, st = LuxCore.setup(rng, chain)
            (; offset = st.layer_1.offset, rng = copy(rng))
        end
        @test setups[1].rng != setups[2].rng
        @test [st.offset for st in stored] == [st.offset for st in setups]
        @test [st.rng for st in stored] == [st.rng for st in setups]
        @test !any(st -> st.rng isa Random.TaskLocalRNG, stored)
        for block in md.blocks[1:2]
            @test getp(prob, block.xs)(prob) == rand(rng, Float64, 1, 4)
        end

        X = [0.1 0.7 0.4 0.7]
        phis = [NeuralPDE.trial_function(net, prob.u0) for net in md.networks]
        expected = [
            0.8 .* X .+ (st.offset + rand(copy(st.rng), Float64)) for st in setups
        ]
        @test [phi(X) for phi in phis] ≈ expected
        fields = [phi(X) for phi in phis]
        loss = prob.f(prob.u0, prob.p)
        gradient = ForwardDiff.gradient(w -> prob.f(w, prob.p), prob.u0)
        rand(Random.default_rng(), 8)
        @test [phi(X) for phi in phis] == fields
        @test prob.f(prob.u0, prob.p) == loss
        @test ForwardDiff.gradient(w -> prob.f(w, prob.p), prob.u0) == gradient
        @test [st.rng for st in stored] == [st.rng for st in setups]
    end

    @testset "default-RNG hidden state of RNNCell" begin
        init_state(rng, dims...) = randn(rng, Float32, dims...)
        chain = Chain(RNNCell(1 => 1, identity; init_state), WrappedFunction(first))
        Random.seed!(2024)
        prob = discretize(field_system, PhysicsInformedNN(chain, GridTraining(0.25)))
        net = only(pinn_metadata(prob).networks)
        model = ModelingToolkitNeuralNets.get_network(getdefault(net.NN))
        phi = NeuralPDE.trial_function(net, prob.u0)
        X = [0.25;;]
        field = phi(X)
        loss = prob.f(prob.u0, prob.p)
        gradient = fixed_state_default_gradient(prob)
        @test gradient ≈ ForwardDiff.gradient(w -> prob.f(w, prob.p), prob.u0)
        rand(Random.default_rng(), 8)
        @test phi(X) == field
        @test prob.f(prob.u0, prob.p) == loss
        @test fixed_state_default_gradient(prob) == gradient
        @test !(model.st.layer_1.rng isa Random.TaskLocalRNG)
    end

    @testset "default-RNG aliases share one snapshot" begin
        chain = Chain(AliasRNGLayer())
        Random.seed!(41)
        prob = discretize(field_system, PhysicsInformedNN(chain, GridTraining(0.25)))
        net = only(pinn_metadata(prob).networks)
        model = ModelingToolkitNeuralNets.get_network(getdefault(net.NN))
        stored = model.st.layer_1
        @test stored.primary === stored.mirror
        @test !(stored.primary isa Random.TaskLocalRNG)
        Random.seed!(41)
        snapshot = copy(Random.default_rng())
        @test stored.primary == snapshot
        draws = rand(copy(snapshot), Float64, 2)
        phi = NeuralPDE.trial_function(net, prob.u0)
        X = [0.1 0.7 0.4 0.7]
        @test phi(X) ≈ 0.8 .* X .+ (draws[1] - draws[2])
        gradient = fixed_state_default_gradient(prob)
        @test gradient ≈ ForwardDiff.gradient(w -> prob.f(w, prob.p), prob.u0)
        rand(Random.default_rng(), 8)
        @test phi(X) ≈ 0.8 .* X .+ (draws[1] - draws[2])
        @test fixed_state_default_gradient(prob) == gradient
        @test stored.primary == snapshot
    end

    adapters = (
        "tuple with nothing" => (pack_with_nothing, first),
        "named tuple" => (pack_named, unpack_named),
    )
    @testset "intermediate metadata between layers: $name" for (name, (pack, unpack)) in adapters,
            derivative in (FiniteDifferenceDerivative(), EnzymeForwardDerivative())
        Ds = Differential(s)
        @named periodic_system = PDESystem(
            [Ds(v(s)) ~ cos(s)], [v(0.0) ~ 0.0], [s ∈ Interval(0.0, 2π)], [s], [v(s)]
        )
        chain = Chain(
            PeriodicEmbedding([1], [2π]), WrappedFunction(pack), WrappedFunction(unpack),
            Dense(2, 1)
        )
        prob = discretize(
            periodic_system,
            PhysicsInformedNN(chain, GridTraining(0.25); rng = Xoshiro(77), derivative)
        )
        net = only(pinn_metadata(prob).networks)
        model = ModelingToolkitNeuralNets.get_network(getdefault(net.NN))
        frequencies = model.st.layer_1.k
        initial_frequencies = copy(frequencies)
        ps, st = LuxCore.setup(Xoshiro(77), chain)
        X = [0.1 0.7 0.4 0.7]
        expected = first(chain(X, ComponentArray{Float64}(ps), LuxCore.testmode(st)))
        phi = NeuralPDE.trial_function(net, prob.u0)
        @test phi(X) ≈ expected
        @test hcat((phi(X[:, i:i]) for i in axes(X, 2))...) ≈ expected
        @test fixed_state_default_gradient(prob) ≈
            ForwardDiff.gradient(w -> prob.f(w, prob.p), prob.u0) rtol = 1.0e-6
        @test phi(X) ≈ expected
        @test frequencies == initial_frequencies
    end

    @testset "captured-data loss for multi-network parameter estimation" begin
        @parameters t rate
        @variables u(..) v(..)
        Dt = Differential(t)
        @named inverse_system = PDESystem(
            [Dt(u(t)) ~ rate * v(t), Dt(v(t)) ~ u(t) - v(t)],
            [u(0.0) ~ 1.0, v(0.0) ~ 0.0], [t ∈ Interval(0.0, 1.0)], [t], [u(t), v(t)],
            [rate]; initial_conditions = Dict(rate => 1.25)
        )
        chains = [Chain(Dense(1, 3, tanh), Dense(3, 1)) for _ in 1:2]
        additional_loss = let X = [0.25 0.5 0.75], data = [1.0 1.5 2.0; 0.25 0.5 1.0]
            function (phi, θ, p)
                @assert parent(θ.u) === θ.u && parent(θ.v) === θ.v
                return sum(abs2, phi.u(X, θ.u) .- data[1:1, :]) +
                    sum(abs2, p[1] .* phi.v(X, θ.v) .- data[2:2, :])
            end
        end
        prob = discretize(
            inverse_system,
            PhysicsInformedNN(
                chains, GridTraining(0.25); rng = Xoshiro(81), param_estim = true, additional_loss
            )
        )
        @test prob.f.adtype isa AutoEnzyme
        expected = ForwardDiff.gradient(w -> prob.f(w, prob.p), prob.u0)
        @test any(!iszero, expected[1:(end - 1)])
        @test !iszero(last(expected))
        @test fixed_state_default_gradient(prob) ≈ expected rtol = 1.0e-6
    end
end
