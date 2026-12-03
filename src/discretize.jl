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
    pinned = pinned_values(get_bcs(pdesys), v)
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
    flat_init_params(init)

Normalize the `init_params` of a [`PhysicsInformedNN`](@ref) to a vector with one flat
parameter vector per network: a flat vector, a Lux parameter `NamedTuple` or a
`ComponentArray` describes a single network, and a vector of those one network each.
"""
flat_init_params(x::Union{AbstractVector{<:Number}, NamedTuple}) = [flat_params(x)]
flat_init_params(x::AbstractVector) = map(flat_params, x)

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
    init = disc.init_params === nothing ? nothing : flat_init_params(disc.init_params)
    nnets = shared ? 1 : ndv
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

"""
    FixedStateLayer(layer, st, plan, uniq)

Evaluate `layer` with the constant Lux state `st`. The generated objective calls networks
through `LuxCore.stateless_apply`, which passes an empty state, so a layer that keeps data in
its state (for example `Boltz.Layers.PeriodicEmbedding`) is wrapped with its initial state.
`plan`/`uniq` describe the mutable leaves of `st` so each evaluation copies them once while
preserving aliases between fields of the state tree.
"""
@concrete struct FixedStateLayer <: AbstractLuxWrapperLayer{:layer}
    layer
    st
    plan
    uniq
end

LuxCore.initialstates(::AbstractRNG, ::FixedStateLayer) = NamedTuple()
# Enzyme needs independent input storage for leaf calls in different branches.
# Evaluate containers without merging the updated sublayer states into the output.
(l::FixedStateLayer)(x, ps, st) = (_stateless_apply(l.layer, x, ps, fresh_state(l)), st)

_copy_layer_input(x::AbstractArray) = copy(x)
_copy_layer_input(x::Union{Tuple, NamedTuple}) = map(_copy_layer_input, x)
# Layers may pass immutable metadata (`nothing`, symbols, numbers) between each other.
_copy_layer_input(x) = x
_stateless_apply(layer, x, ps, st) = first(LuxCore.apply(layer, _copy_layer_input(x), ps, st))
function _stateless_apply(layer::Chain, x, ps, st)
    return _chain_stateless_apply(layer, x, ps, st)
end

@generated function _chain_stateless_apply(
        chain::Chain, x, ps, st::NamedTuple{fields}
    ) where {fields}
    expr = :x
    for (i, f) in enumerate(fields)
        expr = :(_stateless_apply(chain[$i], $expr, ps.$f, st.$f))
    end
    return expr
end

function _stateless_apply(layer::SkipConnection, x, ps, st)
    if layer.connection isa AbstractLuxLayer
        y = _stateless_apply(layer.layers, x, ps.layers, st.layers)
        return _stateless_apply(layer.connection, (y, x), ps.connection, st.connection)
    end
    y = _stateless_apply(layer.layers, x, ps, st)
    return layer.connection(y, _copy_layer_input(x))
end

function _stateless_apply(layer::Parallel, x, ps, st)
    if layer.connection isa AbstractLuxLayer
        ys = _branch_stateless_apply(layer.layers, nothing, x, ps.layers, st.layers, Val(true))
        return _stateless_apply(layer.connection, ys, ps.connection, st.connection)
    end
    return _branch_stateless_apply(layer.layers, layer.connection, x, ps, st, Val(true))
end

function _stateless_apply(layer::BranchLayer, x, ps, st)
    if layer.fusion isa AbstractLuxLayer
        ys = _branch_stateless_apply(layer.layers, nothing, x, ps.layers, st.layers, Val(false))
        return _stateless_apply(layer.fusion, ys, ps.fusion, st.fusion)
    end
    return _branch_stateless_apply(layer.layers, layer.fusion, x, ps, st, Val(false))
end

function _stateless_apply(layer::Maxout, x, ps, st)
    return _branch_stateless_apply(
        layer.layers, Base.Broadcast.BroadcastFunction(max), x, ps, st, Val(false)
    )
end

@generated function _branch_stateless_apply(
        layers::NamedTuple{names}, connection::C, x::X, ps, st, ::Val{split_input}
    ) where {names, C, X, split_input}
    input(i) = split_input && X <: Tuple ? :(x[$i]) : :x
    calls = [
        :(_stateless_apply(layers.$name, $(input(i)), ps.$name, st.$name))
            for (i, name) in enumerate(names)
    ]
    combine = C === Nothing ? :tuple : :connection
    return Expr(:call, combine, calls...)
end

function _stateless_apply(layer::PairwiseFusion, x, ps, st)
    return _pairwise_stateless_apply(layer.layers, layer.connection, x, ps, st)
end

@generated function _pairwise_stateless_apply(
        layers::NamedTuple{names}, connection, x::X, ps, st
    ) where {names, X}
    input(i) = X <: Tuple ? :(x[$i]) : :x
    expr = input(1)
    for (i, name) in enumerate(names)
        y = :(_stateless_apply(layers.$name, $expr, ps.$name, st.$name))
        expr = :(connection($y, _copy_layer_input($(input(i + 1)))))
    end
    return expr
end

# Slots identify unique mutable objects, ordered after their nested dependencies.
struct _CopiedSlot{I} end
struct _RefStatePlan{S, T}
    value::T
end
struct _ArrayStatePlan{T}
    values::T
end
struct _StateAliasPlan{F, P, I}
    rebuild::F
    parent::P
    indices::I
end

# Ref(array, i) has no public accessor for its backing array or index.
const _StateElementRef = Base.RefArray{T, A, Nothing} where {T, A <: AbstractArray{T}}
_state_alias(x::SubArray) = (view, parent(x), parentindices(x))
_state_alias(x::_StateElementRef) = (_state_element_ref, getfield(x, :x), (getfield(x, :i),))
_state_element_ref(array, i) = Ref(array, i)

function _state_plan(st)
    uniq = Any[]
    seen = IdDict{Any, Int}()
    plan = _state_plan(st, seen, uniq)
    return plan, Tuple(uniq)
end

_state_plan(x::NamedTuple, seen, uniq) = map(v -> _state_plan(v, seen, uniq), x)
_state_plan(x::Tuple, seen, uniq) = map(v -> _state_plan(v, seen, uniq), x)
function _state_plan(x::Union{AbstractArray, Ref, AbstractRNG}, seen, uniq)
    i = get(seen, x, 0)
    i == 0 || return _CopiedSlot{i}()
    entry = _state_copy_plan(x, seen, uniq)
    push!(uniq, entry)
    seen[x] = length(uniq)
    return _CopiedSlot{length(uniq)}()
end
_state_plan(x, seen, uniq) = x

_state_copy_plan(x, seen, uniq) = x
function _state_copy_plan(x::Ref{S}, seen, uniq) where {S}
    value = isassigned(x) ? Some(_state_plan(x[], seen, uniq)) : nothing
    return _RefStatePlan{S, typeof(value)}(value)
end
_state_copy_plan(x::SubArray, seen, uniq) = _state_alias_plan(x, seen, uniq)
_state_copy_plan(x::_StateElementRef, seen, uniq) = _state_alias_plan(x, seen, uniq)
function _state_alias_plan(x, seen, uniq)
    rebuild, array, indices = _state_alias(x)
    return _StateAliasPlan(
        rebuild, _state_plan(array, seen, uniq), _state_plan(indices, seen, uniq)
    )
end
function _state_copy_plan(x::AbstractArray, seen, uniq)
    return isbitstype(eltype(x)) || isempty(x) ? x :
        _ArrayStatePlan(map(v -> _state_plan(v, seen, uniq), x))
end

@inline _copy_planned_state(x, bufs) = copy(x)
@inline _copy_planned_state(::_RefStatePlan{S, Nothing}, bufs) where {S} = Ref{S}()
@inline function _copy_planned_state(x::_RefStatePlan{S}, bufs) where {S}
    return Ref{S}(_build_state(something(x.value), bufs))
end
@inline function _copy_planned_state(x::_ArrayStatePlan, bufs)
    return map(v -> _build_state(v, bufs), x.values)
end

@inline function _copy_planned_state(x::_StateAliasPlan, bufs)
    return x.rebuild(_build_state(x.parent, bufs), _build_state(x.indices, bufs)...)
end

@inline @generated function _copy_state_buffers(plans::T) where {T <: Tuple}
    copies = [gensym(:state) for _ in 1:fieldcount(T)]
    assignments = [
        :($(copies[i]) = _copy_planned_state(plans[$i], $(Expr(:tuple, copies[1:(i - 1)]...))))
            for i in eachindex(copies)
    ]
    return Expr(:block, assignments..., Expr(:tuple, copies...))
end

fresh_state(l::FixedStateLayer) = _build_state(l.plan, _copy_state_buffers(l.uniq))

@inline _build_state(plan::NamedTuple, bufs) = map(v -> _build_state(v, bufs), plan)
@inline _build_state(plan::Tuple, bufs) = map(v -> _build_state(v, bufs), plan)
@inline _build_state(::_CopiedSlot{i}, bufs) where {i} = bufs[i]
@inline _build_state(x, bufs) = x

# Inference mode and precision share a traversal so mutable state retains its aliases.
normalize_state(::Type{T}, x) where {T} = normalize_state(T, x, IdDict())
function normalize_state(::Type{T}, x::Union{AbstractArray, Ref}, seen) where {T}
    return get!(seen, x) do
        _normalize_state(T, x, seen)
    end
end
function normalize_state(::Type{T}, x::NamedTuple{names}, seen) where {T, names}
    normalized = map(names, values(x)) do name, value
        if name === :training && value isa Union{Bool, Val{true}, Val{false}}
            return Val(false)
        end
        return normalize_state(T, value, seen)
    end
    return NamedTuple{names}(normalized)
end
normalize_state(::Type{T}, x::Tuple, seen) where {T} = map(v -> normalize_state(T, v, seen), x)
# A `TaskLocalRNG` is a handle to the caller's live default RNG. Fix the stream position at
# which setup returned, as an independent generator shared by every alias in the state.
function normalize_state(::Type, x::Random.TaskLocalRNG, seen)
    return get!(() -> copy(x), seen, x)
end
normalize_state(::Type, x, seen) = x
function _normalize_state(::Type{T}, x::AbstractArray, seen) where {T}
    eltype(x) <: AbstractFloat && return convert(AbstractArray{T}, x)
    isempty(x) && return x
    return isbitstype(eltype(x)) && !(eltype(x) <: Union{Tuple, NamedTuple}) ?
        x : map(v -> normalize_state(T, v, seen), x)
end

_normalize_ref_type(::Type{T}, ::Type{Array{F, N}}) where {T, F <: AbstractFloat, N} = Array{T, N}
function _normalize_ref_type(::Type{T}, ::Type{AbstractArray{F, N}}) where {T, F <: AbstractFloat, N}
    return AbstractArray{T, N}
end

function _normalize_ref_type(::Type{T}, ::Type{S}) where {T, S}
    # Keep the existing assignment types of union-typed caches.
    return S isa Union ? Union{S, _normalize_ref_type(T, S.a), _normalize_ref_type(T, S.b)} : S
end

function _normalize_state(::Type{T}, x::Ref{S}, seen) where {T, S}
    normalized_type = _normalize_ref_type(T, S)
    isassigned(x) || return Ref{normalized_type}()
    value = normalize_state(T, x[], seen)
    value isa normalized_type && return Ref{normalized_type}(value)
    return normalized_type isa Union ? Ref{Union{normalized_type, typeof(value)}}(value) : Ref(value)
end
_normalize_state(::Type{T}, x::SubArray, seen) where {T} = _normalize_state_alias(T, x, seen)
_normalize_state(::Type{T}, x::_StateElementRef, seen) where {T} = _normalize_state_alias(T, x, seen)
function _normalize_state_alias(::Type{T}, x, seen) where {T}
    rebuild, array, indices = _state_alias(x)
    return rebuild(normalize_state(T, array, seen), normalize_state(T, indices, seen)...)
end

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
    st = normalize_state(T, st)
    plan, uniq = _state_plan(st)
    return FixedStateLayer(chain, st, plan, uniq)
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
pass (which would scalarize them) is involved. All keyword arguments are forwarded to the
`OptimizationProblem` constructor; in particular `adtype` selects the automatic
differentiation backend (default [`default_adtype`](@ref)) and `weights` scalarizes the costs with
a weighted sum. Parameters of the `PDESystem` without a value in
`pdesys.initial_conditions` must be given through `p`, a collection of `parameter =>
value` pairs.
"""
function SciMLBase.discretize(
        pdesys::PDESystem, disc::PhysicsInformedNN; adtype = nothing, p = (),
        kwargs...
    )
    sys = symbolic_discretize(pdesys, disc)
    md = pinn_metadata(sys)
    adtype = isnothing(adtype) ? default_adtype(md) : adtype
    csys = complete(sys)
    PDEBase.add_metadata!(md, csys)
    op = operating_point(md, disc.rng)
    for (k, val) in p
        op[k] = val
    end
    return OptimizationProblem(csys, op; adtype, u0_eltype = _param_eltype(disc), kwargs...)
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
    for p in md.ps
        haskey(ics, p) && (op[p] = ics[p])
    end
    return op
end

"""
    resample!(p, md::PINNMetadata; rng = md.disc.rng)

Draw new collocation points for every residual block whose training strategy resamples
(`StochasticTraining` and `QuasiRandomTraining` with `resampling = true`) and store
them in the parameter object `p` of the compiled problem. Use it in a `solve` callback to
recover stochastic training:

```julia
md = pinn_metadata(prob)
cb = (state, loss) -> (resample!(state.p, md); false)
solve(prob, Adam(); callback = cb, maxiters = 1000)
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
