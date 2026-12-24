"""
    symbolic_discretize(pdesys::PDESystem, discretization::PhysicsInformedNN)

Lower `pdesys` into a `ModelingToolkit.System` describing the physics-informed neural
network training problem. This runs PDEBase's optimization-system discretization driver
with the hooks implemented below.

Every dependent variable `u(x, t)` is replaced by a `ModelingToolkitNeuralNets`
symbolic network evaluated on a matrix of collocation points, `Differential`s are lowered
with `discretization.derivative`, and every equation becomes one [`ResidualBlock`](@ref)
with its own collocation array parameter. The returned `System` has:

* unknowns: the flat network parameter vectors (and the `PDESystem` parameters when
  `param_estim = true`);
* parameters: the collocation matrices and quadrature weights of each equation, the
  network callables, and the `PDESystem` parameters;
* costs: one mean squared (or quadrature-weighted) residual per PDE, one per boundary
  condition when `boundary_policy == :penalty`, and the `additional_loss` cost;
* constraints: the pointwise boundary residuals when `boundary_policy == :constraints`.

The [`PINNMetadata`](@ref) describing the discretization is stored in the system
metadata under `ModelingToolkitBase.ProblemTypeCtx`.

An array argument, as in `u(t, x)` with `@parameters x[1:d]`, is packed into the
network input `[t; vec(x)]` before lowering. `Differential(x[i])` is the derivative
along that packed slot. The declared grouping is stored on the [`TrialNetwork`](@ref).
"""
SciMLBase.symbolic_discretize(::PDESystem, ::PhysicsInformedNN)

"""
    CollocationSpace

The discrete space of a `PhysicsInformedNN` discretization: the variable map of the
system, the trial networks, the symbols standing in for the `PDESystem` parameters and
the boundary-pinned coordinate values.
"""
struct CollocationSpace{V, I, N, P, S, Q, D, T, B} <: PDEBase.AbstractDiscreteSpace
    varmap::V
    ivs::I
    networks::N
    netmap::P
    ps::S
    param_syms::Q
    pinned::D
    eltype::Type{T}
    dom_bounds::B
end

mutable struct PINNState <: PDEBase.AbstractDiscretizationState
    blocks::Vector{ResidualBlock}
end

PDEBase.construct_disc_state(::PhysicsInformedNN) = PINNState(ResidualBlock[])

function PDEBase.construct_discrete_space(
        v::PDEBase.VariableMap, pdesys::PDESystem, disc::PhysicsInformedNN
    )
    T = _param_eltype(disc)
    networks = build_networks(disc, v, pdesys, T)
    netmap = Dict(net.depvar => net for net in networks)
    ps = _pdesys_params(pdesys)
    param_syms = if disc.param_estim
        Dict{Any, Any}(unwrap(p) => tovar(p) for p in ps)
    else
        Dict{Any, Any}(unwrap(p) => wrap(unwrap(p)) for p in ps)
    end
    pinned = pinned_values(get_bcs(pdesys), pdesys)
    return CollocationSpace(
        v, collect(get_ivs(pdesys)), networks, netmap, ps, param_syms, pinned, T,
        _domain_bounds(pdesys)
    )
end

# `v.intervals` only covers independent variables that appear as dependent-variable
# arguments; `Integral` bounds can make a variable free without one, so fall back to
# the declared domains.
function _domain_bounds(pdesys)
    bounds = Dict{Any, Any}()
    for d in get_domain(pdesys)
        vars = unwrap(d.variables)
        vars = iscall(vars) && operation(vars) === tuple ? arguments(vars) : (vars,)
        for v in vars
            bounds[unwrap(v)] = (
                DomainSets.infimum(d.domain), DomainSets.supremum(d.domain),
            )
        end
    end
    return bounds
end

function _iv_interval(s::CollocationSpace, x)
    x = unwrap(x)
    return get(() -> s.varmap.intervals[x], s.dom_bounds, x)
end

function PDEBase.construct_differential_discretizer(
        pdesys, s::CollocationSpace, disc::PhysicsInformedNN, orders
    )
    return disc.derivative
end

function PDEBase.discretize_equation!(
        state::PINNState, eq::Equation, kind::Symbol, s::CollocationSpace, derivative,
        disc::PhysicsInformedNN
    )
    index = count(b -> b.kind == kind, state.blocks) + 1
    push!(state.blocks, residual_block(eq, kind, index, s, derivative, disc))
    return nothing
end

function PDEBase.generate_metadata(
        s::CollocationSpace, disc::PhysicsInformedNN, pdesys, boundarymap, complexmap, u0
    )
    eval_grid = Dict(
        unwrap(x) => range(_iv_interval(s, x)...; length = disc.eval_points)
            for x in s.ivs
    )
    return PINNMetadata(pdesys, disc, s.varmap, s.networks, ResidualBlock[], s.ps, eval_grid)
end

function PDEBase.generate_system(
        state::PINNState, s::CollocationSpace, u0, tspan, md::PINNMetadata,
        disc::PhysicsInformedNN; checks = true
    )
    blocks = state.blocks
    append!(md.blocks, blocks)
    T = s.eltype
    costs = Num[]
    constraints = Equation[]
    for b in blocks
        if b.kind == :bc && disc.boundary_policy == :constraints
            push!(constraints, b.residual ~ zeros(T, 1, b.npoints))
        else
            push!(costs, block_cost(b))
        end
    end

    nets = unique_networks(s.networks)
    unknowns_ = Any[net.θ for net in nets]
    params_ = Any[net.NN for net in nets]
    for b in blocks
        b.xs === nothing || push!(params_, b.xs)
        b.w === nothing || push!(params_, b.w)
        append!(params_, b.extra_params)
    end
    psyms = [s.param_syms[unwrap(p)] for p in s.ps]
    if disc.param_estim
        append!(unknowns_, psyms)
    else
        append!(params_, psyms)
    end

    if disc.additional_loss !== nothing
        al = AdditionalLoss(
            disc.additional_loss, Tuple(Symbol(nameof(net.depvar)) for net in nets),
            Tuple(getdefault(net.NN) for net in nets), Tuple(net.output for net in nets)
        )
        alsym = additional_loss_parameter(al)
        push!(params_, alsym)
        push!(costs, alsym((net.θ for net in nets)..., psyms...))
    end

    return System(
        Equation[], unknowns_, params_; costs, constraints, name = nameof(md.pdesys),
        metadata = [ProblemTypeCtx => md], checks
    )
end

_param_eltype(disc::PhysicsInformedNN) = _param_eltype(disc.init_params)
_param_eltype(::Nothing) = Float64
_param_eltype(x::AbstractVector{<:Number}) = float(eltype(x))
_param_eltype(x::NamedTuple) = _param_eltype(flat_params(x))
_param_eltype(x::AbstractVector) = promote_type(map(_param_eltype, x)...)

flat_params(x::AbstractVector{<:Number}) = collect(x)
flat_params(x::NamedTuple) = collect(ComponentArray(x))

"""
    flat_params(chain, x)

Flatten the parameters `x` of `chain` in the order `chain` reads them back. A flat vector is
taken as it is. The fields of a Lux parameter `NamedTuple` or a `ComponentArray` are put in
the order of `LuxCore.initialparameters(rng, chain)` first, since the trained network is
rebuilt from that order.
"""
flat_params(chain, x::AbstractVector{<:Number}) = collect(x)
function flat_params(chain, x::ComponentArray)
    return isempty(propertynames(x)) ? collect(x) : flat_params(chain, NamedTuple(x))
end
function flat_params(chain, x::NamedTuple)
    template = LuxCore.initialparameters(Random.Xoshiro(0), chain)
    return flat_params(lux_order(template, x, ()))
end

lux_order(template, x, path) = x
function lux_order(template::NamedTuple, x::NamedTuple, path)
    issetequal(keys(template), keys(x)) || throw(
        ArgumentError(
            "`init_params$(join(map(k -> ".$k", path)))` has the fields $(keys(x)), but \
            the network has $(keys(template))."
        )
    )
    return NamedTuple{keys(template)}(
        map(k -> lux_order(template[k], x[k], (path..., k)), keys(template))
    )
end

"""
    flat_init_params(chains, init)

Normalize the `init_params` of a [`PhysicsInformedNN`](@ref) to a vector with one flat
parameter vector per network in `chains`: a flat vector, a Lux parameter `NamedTuple` or a
`ComponentArray` describes a single network, and a vector of those one network each.
"""
function flat_init_params(chains, x::Union{AbstractVector{<:Number}, NamedTuple})
    return [flat_params(first(chains), x)]
end
function flat_init_params(chains, x::AbstractVector)
    length(x) == length(chains) || return map(flat_params, x)
    return map(flat_params, chains, x)
end

function _pdesys_params(pdesys)
    ps = get_ps(pdesys)
    ps isa SciMLBase.NullParameters && return Num[]
    return collect(ps)
end

unique_networks(networks) = unique(net -> unwrap(net.θ), networks)

"""
    build_networks(disc, v, dvs, T)

Create one [`TrialNetwork`](@ref) per dependent variable. A vector of chains gives one
network per dependent variable; a single chain is shared, with its `i`-th output
representing the `i`-th dependent variable.
"""
function build_networks(disc::PhysicsInformedNN, v, pdesys, T)
    dvs = v.depvar_ops
    ndv = length(dvs)
    # `v.args` takes the arguments of the last seen call, which for `Integral`
    # integrands may be the integrating variable; the declared signature is canonical.
    declared = Dict(
        unwrap(operation(dv)) => Any[unwrap(a) for a in arguments(dv)]
            for dv in get_dvs(pdesys)
    )
    chains = disc.chain isa AbstractArray ? disc.chain : fill(disc.chain, ndv)
    length(chains) == ndv || throw(
        ArgumentError(
            "Got $(length(chains)) chains for $(ndv) dependent variables; pass one chain \
            per dependent variable or a single shared chain."
        )
    )
    shared = !(disc.chain isa AbstractArray) && ndv > 1
    nnets = shared ? 1 : ndv
    init = disc.init_params === nothing ? nothing :
        flat_init_params(chains[1:nnets], disc.init_params)
    init === nothing || length(init) == nnets || throw(
        ArgumentError("`init_params` must have one entry per network, got $(length(init)).")
    )
    networks = TrialNetwork[]
    shared_net = nothing
    for (i, op) in enumerate(dvs)
        args = get(() -> v.args[op], declared, unwrap(op))
        n_in = length(args)
        entry = _packing_entry(op)
        groups = entry === nothing ? nothing : entry.groups
        original = entry === nothing ? nothing : entry.original
        expanded_dv = entry === nothing ? nothing : entry.expanded
        if shared
            if shared_net === nothing
                allargs = unique(
                    reduce(vcat, [get(() -> v.args[d], declared, unwrap(d)) for d in dvs])
                )
                length(allargs) == n_in || throw(
                    ArgumentError(
                        "A shared chain requires every dependent variable to have the same \
                        arguments."
                    )
                )
                shared_net = symbolic_network(
                    chains[1], :NN, n_in, ndv, T, init === nothing ? nothing : init[1], disc.rng
                )
            end
            NN, θ = shared_net
            push!(
                networks, TrialNetwork(
                    op, args, NN, θ, i, ndv, chains[1], groups, original, expanded_dv
                )
            )
        else
            name = nameof(op)
            NN, θ = symbolic_network(
                chains[i], name, n_in, 1, T, init === nothing ? nothing : init[i], disc.rng
            )
            push!(
                networks, TrialNetwork(
                    op, args, NN, θ, 1, 1, chains[i], groups, original, expanded_dv
                )
            )
        end
    end
    return networks
end

@concrete struct FixedStateLayer <: AbstractLuxWrapperLayer{:layer}
    layer
    st
end

LuxCore.initialstates(::AbstractRNG, ::FixedStateLayer) = NamedTuple()

@inline function (l::FixedStateLayer)(x, ps, st)
    return _apply_fixed_state(l.layer, x, ps, l.st), st
end

@inline function _apply_fixed_state(layer, x, ps, st)
    return first(@inline LuxCore.apply(layer, x, ps, st))
end

# Keep the discarded Lux state out of the differentiated chain computation.
@inline @generated function _apply_fixed_state(
        chain::Chain, x, ps, st::NamedTuple{fields}
    ) where {fields}
    expr = :x
    for (i, name) in enumerate(fields)
        expr = :(_apply_fixed_state(chain[$i], $expr, ps.$name, st.$name))
    end
    return expr
end

struct FixedStateVector{N, T, V} <: AbstractVector{T}
    values::V
end

function FixedStateVector{N, T}(values::NTuple{N, T}) where {N, T}
    return FixedStateVector{N, T, typeof(values)}(values)
end

# Enzyme needs Float32 state returned by a layer to have no active fields.
function FixedStateVector{N, Float32}(values::NTuple{N, Float32}) where {N}
    return FixedStateVector{N, Float32, Val{values}}(Val(values))
end

Base.size(::FixedStateVector{N}) where {N} = (N,)
Base.getindex(x::FixedStateVector, i::Int) = x.values[i]
Base.getindex(::FixedStateVector{N, Float32, Val{values}}, i::Int) where {N, values} = values[i]

function _fixed_state_vector(layer, ::Type{T}, field, x::Vector{<:AbstractFloat}) where {T}
    return convert(Vector{T}, x)
end

function _prepare_fixed_state_entry(
        layer, ::Type{T}, field::Val, value::Vector{<:AbstractFloat}
    ) where {T}
    return _fixed_state_vector(layer, T, field, value)
end
function _prepare_fixed_state_entry(layer, ::Type{T}, ::Val, value) where {T}
    return _prepare_fixed_state(layer, T, value)
end

function _prepare_fixed_state(layer, ::Type{T}, x::Tuple) where {T}
    return map(v -> _prepare_fixed_state(layer, T, v), x)
end
function _prepare_fixed_state(layer, ::Type{T}, x::NamedTuple{names}) where {T, names}
    values_in_testmode = map(names, values(x)) do name, value
        if name === :training && value isa Union{Bool, Val{true}, Val{false}}
            return Val(false)
        end
        return _prepare_fixed_state_entry(layer, T, Val(name), value)
    end
    return NamedTuple{names}(values_in_testmode)
end
function _prepare_fixed_state(
        layers::NamedTuple{names}, ::Type{T}, x::NamedTuple{names}
    ) where {T, names}
    values_in_testmode = map(names) do name
        return _prepare_fixed_state(getfield(layers, name), T, getfield(x, name))
    end
    return NamedTuple{names}(values_in_testmode)
end
function _prepare_fixed_state(
        layer::LuxCore.AbstractLuxContainerLayer{fields}, ::Type{T}, x::NamedTuple{fields}
    ) where {T, fields}
    values_in_testmode = map(fields) do field
        return _prepare_fixed_state(getfield(layer, field), T, getfield(x, field))
    end
    return NamedTuple{fields}(values_in_testmode)
end
function _prepare_fixed_state(
        layer::LuxCore.AbstractLuxWrapperLayer{field}, ::Type{T}, x::NamedTuple
    ) where {T, field}
    return _prepare_fixed_state(getfield(layer, field), T, x)
end
function _prepare_fixed_state(
        layer::LuxCore.AbstractLuxWrapperLayer{field}, ::Type{T}, x
    ) where {T, field}
    return _prepare_fixed_state(getfield(layer, field), T, x)
end
function _prepare_fixed_state(
        layer::LuxCore.AbstractLuxWrapperLayer{field}, ::Type{T}, x::Tuple
    ) where {T, field}
    return _prepare_fixed_state(getfield(layer, field), T, x)
end
function _prepare_fixed_state(
        layer::LuxCore.AbstractLuxWrapperLayer{field}, ::Type{T},
        x::AbstractArray{<:AbstractFloat}
    ) where {T, field}
    return _prepare_fixed_state(getfield(layer, field), T, x)
end
function _prepare_fixed_state(
        layer::LuxCore.AbstractLuxWrapperLayer{field}, ::Type{T},
        x::Vector{<:AbstractFloat}
    ) where {T, field}
    return _prepare_fixed_state(getfield(layer, field), T, x)
end
function _prepare_fixed_state(layer, ::Type{T}, x::Vector{<:AbstractFloat}) where {T}
    return _fixed_state_vector(layer, T, nothing, x)
end
function _prepare_fixed_state(layer, ::Type{T}, x::AbstractArray{<:AbstractFloat}) where {T}
    return convert(AbstractArray{T}, x)
end
_prepare_fixed_state(layer, ::Type, x) = x

_stateless_state(layer) = NamedTuple()
_stateless_state(layers::NamedTuple) = map(_stateless_state, layers)
function _stateless_state(layer::LuxCore.AbstractLuxContainerLayer{fields}) where {fields}
    return NamedTuple{fields}(map(f -> _stateless_state(getfield(layer, f)), fields))
end
function _stateless_state(layer::LuxCore.AbstractLuxWrapperLayer{field}) where {field}
    return _stateless_state(getfield(layer, field))
end

# State initialization follows the parameter draws and uses the parameter eltype to avoid
# mixed precisions in layer evaluation.
function with_fixed_state(chain, rng, ::Type{T}) where {T}
    st = LuxCore.initialstates(rng, chain)
    isequal(st, _stateless_state(chain)) && return chain
    return FixedStateLayer(chain, _prepare_fixed_state(chain, T, st))
end

function symbolic_network(chain, name, n_in, nout, T, init, rng)
    init_params = LuxCore.initialparameters(rng, chain)
    NN, p = SymbolicNeuralNetwork(;
        chain = with_fixed_state(chain, rng, T), n_input = n_in, n_output = nout, init_params,
        eltype = T,
        nn_name = Symbol(:NN_, name), nn_p_name = Symbol(:p_, name)
    )
    np = length(getdefault(p))
    θname = Symbol(:θ_, name)
    θ = only(@variables $θname[1:np])
    init === nothing || length(init) == np || throw(
        ArgumentError(
            "`init_params` for `$(name)` has length $(length(init)); the network has \
            $(np) parameters."
        )
    )
    θ0 = init === nothing ? getdefault(p) : Vector{T}(init)
    θ = setdefault(θ, θ0)
    return NN, θ
end

function additional_loss_parameter(al::AdditionalLoss)
    al_sym = only(@parameters (additional_loss::typeof(al))(..) = al [tunable = false])
    return al_sym
end

"""
    residual_block(eq, kind, index, s::CollocationSpace, derivative, disc)

Lower one equation onto its own collocation set and return the [`ResidualBlock`](@ref).
"""
function residual_block(eq, kind, index, s::CollocationSpace, derivative, disc)
    T = s.eltype
    v = s.varmap
    ex = unwrap(eq.lhs - eq.rhs)
    ivs = free_ivs(ex, s.ivs, v.depvar_ops)
    d = length(ivs)
    ivpos = Int[findfirst(y -> isequal(unwrap(y), unwrap(x)), s.ivs) for x in ivs]
    lb = T[_iv_interval(s, x)[1] for x in ivs]
    ub = T[_iv_interval(s, x)[2] for x in ivs]
    bpinned = [get(s.pinned, unwrap(x), Set{Float64}()) for x in ivs]
    npoints = collocation_count(disc.strategy, kind, ivpos, (lb, ub), bpinned)
    xs = if d == 0
        nothing
    else
        xsname = Symbol(:xs_, kind, index)
        only(@parameters $xsname[1:d, 1:npoints] [tunable = false])
    end
    w = if d > 0 && uses_quadrature_weights(disc.strategy)
        wname = Symbol(:w_, kind, index)
        only(@parameters $wname[1:1, 1:npoints] [tunable = false])
    else
        nothing
    end
    iv_index = Dict(unwrap(x) => i for (i, x) in enumerate(ivs))
    iv_global = Dict(unwrap(x) => i for (i, x) in enumerate(s.ivs))
    extras = Any[]
    ctx = LoweringContext(
        xs === nothing ? nothing : unwrap(xs), iv_index, iv_global, s.netmap,
        s.param_syms, derivative, npoints, T, _integral_alg(disc), extras,
        Symbol(kind, index)
    )
    residual = lower(ex, ctx, zeros(T, length(s.ivs)))
    return ResidualBlock(
        eq, kind, ivs, ivpos, (lb, ub), bpinned, xs, w, npoints, residual, extras
    )
end

"""
    block_cost(block::ResidualBlock)

The scalar cost of a residual block: the mean of the squared pointwise residuals, or
their quadrature-weighted sum when the block carries quadrature weights.
"""
function block_cost(b::ResidualBlock)
    r = unwrap(b.residual)
    if !_isarray(r)
        return abs2(b.residual)
    end
    if b.w === nothing
        aop = unwrap(sum(abs2.(wrap(r)) ./ b.npoints))
        args = (r, b.npoints)
        f = _mean_square
    else
        w = unwrap(b.w)
        aop = unwrap(sum(wrap(w) .* abs2.(wrap(r))))
        args = (w, r)
        f = _weighted_square_sum
    end
    return wrap(_with_reduction_term(f, aop, args))
end

# `expand` treats `ArrayOp`s as opaque variables, so reusing the `sum` reduction's
# `ArrayOp` keeps the array arguments out of polyform while `term` makes codegen
# emit a direct call to `f` instead of `mapreduce` (which GPU arrays cannot
# differentiate through `task_local_storage` under Zygote).
function _with_reduction_term(f, aop::SymbolicUtils.BasicSymbolic{T}, args) where {T}
    t = SymbolicUtils.term(f, args...; vartype = T)
    return SymbolicUtils.BSImpl.ArrayOp{T}(
        aop.output_idx, aop.expr, aop.reduce, t;
        type = Real, shape = SymbolicUtils.ShapeVecT()
    )
end

_mean_square(r, n) = sum(abs2.(r)) / n
@register_symbolic _mean_square(r::AbstractArray, n)
function ChainRulesCore.rrule(::typeof(_mean_square), r::AbstractArray, n)
    y = _mean_square(r, n)
    function mean_square_pullback(Δ)
        return ChainRulesCore.NoTangent(), ChainRulesCore.unthunk(Δ) .* (2 .* r ./ n),
            ChainRulesCore.NoTangent()
    end
    return y, mean_square_pullback
end

_weighted_square_sum(w, r) = sum(w .* abs2.(r))
@register_symbolic _weighted_square_sum(w::AbstractArray, r::AbstractArray)
function ChainRulesCore.rrule(
        ::typeof(_weighted_square_sum), w::AbstractArray, r::AbstractArray
    )
    y = _weighted_square_sum(w, r)
    function weighted_square_sum_pullback(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        return ChainRulesCore.NoTangent(), Δ .* abs2.(r), Δ .* (2 .* w .* r)
    end
    return y, weighted_square_sum_pullback
end

"""
    discretize(pdesys::PDESystem, discretization::PhysicsInformedNN; kwargs...)

Build the `OptimizationProblem` for training the physics-informed neural network.

`symbolic_discretize` produces the `System`, the collocation points are sampled with
`discretization.strategy`, and `OptimizationProblem(complete(sys), op; kwargs...)`
generates the objective; the network parameters stay array unknowns, so no `mtkcompile`
pass (which would scalarize them) is involved. Other keyword arguments are forwarded to the
`OptimizationProblem` constructor. The `adtype` keyword selects the automatic
differentiation backend (default [`default_adtype`](@ref)) and `weights` scalarizes the costs with
a weighted sum. Parameters of the `PDESystem` without a value in
`pdesys.initial_conditions` must be given through `p`, a collection of `parameter =>
value` pairs. Floating-point parameter values are converted to the element type of the
network parameters, so that the loss is computed in one precision.

For strategies that resample, the discretizer stores a collocation callback in the
problem's system metadata. Compatible optimizers call it between steps. The user
`callback` runs before the refresh and can stop the solve. Set `resampling = false` on
[`PhysicsInformedNN`](@ref) to keep a fixed batch for the resulting problem.
"""
function SciMLBase.discretize(
        pdesys::PDESystem, disc::PhysicsInformedNN; adtype = nothing, p = (), callback = nothing,
        kwargs...
    )
    sys = symbolic_discretize(pdesys, disc)
    md = pinn_metadata(sys)
    adtype = isnothing(adtype) ? default_adtype(md) : adtype
    csys = complete(sys)
    if disc.resampling && resamples(disc.strategy)
        csys = SymbolicUtils.setmetadata(csys, PINNSamplingCallbackCtx, PINNSamplingCallback(disc.rng))
    end
    PDEBase.add_metadata!(md, csys)
    op = operating_point(md, disc.rng)
    for (k, val) in p
        op[k] = _network_precision(_param_eltype(disc), val)
    end
    prob = OptimizationProblem(csys, op; adtype, u0_eltype = _param_eltype(disc), kwargs...)
    # Symbolic lowering processes callbacks only for time-dependent systems.
    return callback === nothing ? prob : SciMLBase.remake(prob; callback)
end

const PINNOptimizationProblem = OptimizationProblem{
    I, F, U, P, LB, UB, IntFlags, LC, UC, S, PT,
} where {I, F, U, P, LB, UB, IntFlags, LC, UC, S, PT <: PINNMetadata}

struct PINNSavedBatch{P, L}
    points::P
    loss::L
end

mutable struct PINNSamplingHistory
    iteration::Int
    best::Union{Nothing, PINNSavedBatch}
end

struct PINNSamplingCallback{R}
    rng::R
end

struct PINNSamplingCallbackCtx end

struct PINNSamplingRun{S, M, U, H}
    sampling::S
    metadata::M
    user_callback::U
    history::H
    last_iteration::Union{Int, Nothing}
end

function _reset!(history::PINNSamplingHistory)
    history.iteration = 0
    history.best = nothing
    return nothing
end

function _save_collocation_batch(md, p, loss)
    sys = md.metadata[]
    points = [
        sym => copy(getp(sys, sym)(p)) for block in md.blocks
            for sym in (block.xs, block.w) if sym !== nothing
    ]
    return PINNSavedBatch(points, loss)
end

(run::PINNSamplingRun)(state, loss...) = run.sampling(run, state, loss...)

function (sampling::PINNSamplingCallback)(run, state, loss...)
    md, cb = run.metadata, run.user_callback
    history, last_iteration = run.history, run.last_iteration
    p = hasproperty(state, :p) ? state.p : nothing
    p === nothing && return cb(state, loss...)

    iteration = state.iter
    if history !== nothing
        # Optimisers calls back again after differentiating the winning iterate.
        if iteration == history.iteration && iteration == last_iteration
            _reset!(history)
            return cb(state, loss...)
        end
        iteration == 1 && _reset!(history)
        if state.objective < (history.best === nothing ? Inf : history.best.loss)
            history.best = _save_collocation_batch(md, p, state.objective)
        end
    end

    halt = cb(state, loss...)
    if halt === false
        history === nothing || (history.iteration = iteration)
        if last_iteration === nothing || iteration < last_iteration
            resample!(p, md; rng = sampling.rng)
        elseif history !== nothing && history.best !== nothing
            # Optimisers differentiates the winning weights before the replay callback.
            for (sym, points) in history.best.points
                setp(md.metadata[], sym)(p, points)
            end
        end
    else
        history === nothing || _reset!(history)
    end
    return halt
end

function _pinn_sampling_options(prob, alg, kwargs)
    alg isa Optimisers.AbstractRule && SciMLBase.allowscallback(alg) || return kwargs
    md = SciMLBase.problem_type(prob)
    sys = md.metadata[]
    sys === nothing && return kwargs
    sampling = getmetadata(sys, PINNSamplingCallbackCtx, nothing)
    sampling === nothing && return kwargs
    options = (; prob.kwargs..., kwargs...)
    callback = get(options, :callback, Optimization.DEFAULT_CALLBACK)
    callback isa PINNSamplingRun && return kwargs
    maxiters = get(options, :maxiters, nothing)
    iterations = maxiters === nothing ? get(options, :epochs, nothing) : maxiters
    last_iteration = iterations === nothing ? nothing : round(Int, iterations)
    history = get(options, :save_best, true) ? PINNSamplingHistory(0, nothing) : nothing
    return (; kwargs..., callback = PINNSamplingRun(sampling, md, callback, history, last_iteration))
end

function SciMLBase.solve(prob::PINNOptimizationProblem, args...; kwargs...)
    alg = isempty(args) || first(args) === nothing ?
        get(kwargs, :alg, get(prob.kwargs, :alg, nothing)) : first(args)
    options = _pinn_sampling_options(prob, alg, kwargs)
    return invoke(SciMLBase.solve, Tuple{OptimizationProblem, Vararg{Any}}, prob, args...; options...)
end

function default_adtype(md::PINNMetadata)
    any(b -> !isempty(b.extra_params), md.blocks) && return AutoZygote()
    return default_adtype()
end

"""
    pinn_metadata(sys)
    pinn_metadata(prob::OptimizationProblem)

Return the [`PINNMetadata`](@ref) of a `System` produced by `symbolic_discretize` or of
the `OptimizationProblem` produced by `discretize`.
"""
pinn_metadata(sys::System) = getmetadata(sys, ProblemTypeCtx, nothing)
pinn_metadata(prob::OptimizationProblem) = pinn_metadata(prob.f.sys)

function operating_point(md::PINNMetadata, rng)
    op = Dict{Any, Any}()
    for net in unique_networks(md.networks)
        op[net.θ] = getdefault(net.θ)
    end
    for b in md.blocks
        b.xs === nothing && continue
        X, W = sample_points(md.disc.strategy, b, rng)
        op[b.xs] = X
        b.w === nothing || (op[b.w] = W)
    end
    ics = initial_conditions(md.pdesys)
    T = _param_eltype(md.disc)
    for p in md.ps
        haskey(ics, p) && (op[p] = _network_precision(T, Symbolics.value(ics[p])))
    end
    return op
end

_network_precision(T, x) = x
_network_precision(::Type{T}, x::AbstractFloat) where {T} = T(x)
_network_precision(::Type{T}, x::AbstractArray{<:AbstractFloat}) where {T} = T.(x)

"""
    resample!(p, md::PINNMetadata; rng = md.disc.rng)

Draw new collocation points for every residual block whose training strategy resamples
(`StochasticTraining` and `QuasiRandomTraining` with `resampling = true`) and store
them in the parameter object `p` of the compiled problem. For a custom schedule,
disable automatic refresh on [`PhysicsInformedNN`](@ref) and call `resample!` from
your callback:

```julia
disc = PhysicsInformedNN(chain, strategy; resampling = false)
prob = discretize(pdesys, disc)
md = pinn_metadata(prob)
cb = (state, loss) -> (state.iter % 25 == 0 && resample!(state.p, md); false)
solve(prob, Adam(); callback = cb, maxiters = 1000, save_best = false)
```
"""
function resample!(p, md::PINNMetadata; rng = md.disc.rng)
    sys = md.metadata[]
    sys === nothing && throw(ArgumentError("`resample!` needs metadata from `discretize`."))
    resamples(md.disc.strategy) || return p
    for b in md.blocks
        b.xs === nothing && continue
        X, W = sample_points(md.disc.strategy, b, rng)
        setp(sys, b.xs)(p, _similar_array(getp(sys, b.xs)(p), X))
        if b.w !== nothing
            setp(sys, b.w)(p, _similar_array(getp(sys, b.w)(p), W))
        end
    end
    return p
end
resample!(prob::OptimizationProblem; kwargs...) = resample!(prob.p, pinn_metadata(prob); kwargs...)

function _similar_array(dest, src)
    result = similar(dest, eltype(src), size(src))
    copyto!(result, src)
    return result
end
