"""
Bayesian PINN sampler for `PDESystem`s on the NeuralPDE 7 System pipeline.

Each residual block of the discretized `System` becomes a Gaussian likelihood over its
collocation batch; priors cover the network parameter unknowns and (when
`param_estim = true`) the estimated PDE parameters. Sampling reuses the AdvancedHMC
plumbing shared with `ahmc_bayesian_pinn_ode`.
"""

@concrete struct PDELogTargetDensity
    dim::Int
    prob <: SciMLBase.OptimizationProblem
    residual_fns
    stds::Vector{Float64}
    priors <: Vector{<:Distribution}
    extraparams::Int
    dataset
    l2std::Vector{Float64}
    network_fns
    net_lengths::Vector{Int}
    phynewstd::Vector{Float64}
    data_phys  # `nothing` or `θ -> logdensity`, physics likelihood at the dataset points
    L2_loss2   # `nothing` or `(θ, phynewstd) -> logdensity` data-quadrature term
end

function LogDensityProblems.logdensity(ltd::PDELogTargetDensity, θ)
    # The prior is evaluated first so HMC proposals outside its support are
    # rejected with `-Inf` even where the PDE residual cannot be evaluated
    # (for example a positive-only coefficient at a negative proposal).
    # Errors at in-support points still propagate from the residual terms.
    # A `NaN` prior is rejected too: at the support boundary a ForwardDiff dual
    # such as `Dual(0, 1)` compares as positive, and the logpdf evaluates to `NaN`.
    lp = priorlogpdf(ltd, θ)
    (_is_neg_inf(lp) || isnan(lp)) && return oftype(lp, -Inf)
    ll = lp + physics_loglikelihood(ltd, θ) + L2LossData(ltd, θ)
    ltd.data_phys === nothing || (ll += ltd.data_phys(θ))
    ltd.L2_loss2 === nothing || (ll += ltd.L2_loss2(θ, ltd.phynewstd))
    return ll
end

# Works for plain numbers and (nested) ForwardDiff duals alike: comparisons
# and `isinf` act on the primal value.
_is_neg_inf(x) = isinf(x) && x < zero(x)

# A Gaussian noise or prior standard deviation must be finite and strictly positive.
_is_valid_std(σ) = isfinite(σ) && σ > zero(σ)

LogDensityProblems.dimension(ltd::PDELogTargetDensity) = ltd.dim

# Only `logdensity` is implemented; the sampler differentiates it with ForwardDiff.
function LogDensityProblems.capabilities(::Type{<:PDELogTargetDensity})
    return LogDensityProblems.LogDensityOrder{0}()
end

"""
Gaussian likelihood of pointwise residuals `r ~ N(0, σ²)` for one residual batch.
"""
function residual_logpdf(r, σ::Real)
    rvec = vec(r)
    S = float(typeof(σ))
    (!_is_valid_std(σ) || any(!isfinite, rvec)) && return S(-Inf)
    isempty(rvec) && return zero(S)
    normal = Distributions.Normal(zero(σ), σ)
    return sum(ri -> logpdf(normal, ri), rvec)
end

function residual_logpdf(r::Real, σ::Real)
    r = float(r)
    T = typeof(r)
    (isfinite(r) && _is_valid_std(σ)) || return T(-Inf)
    return logpdf(Distributions.Normal(zero(r), T(σ)), r)
end

function physics_loglikelihood(ltd::PDELogTargetDensity, θ)
    pθ = remake(ltd.prob; u0 = θ)
    u, p = state_values(pθ), parameter_values(pθ)
    ll = zero(eltype(θ))
    for (i, f) in enumerate(ltd.residual_fns)
        ll += residual_logpdf(f(u, p), ltd.stds[i])
    end
    return ll
end

@views function priorlogpdf(ltd::PDELogTargetDensity, θ)
    nnwparams = ltd.priors[1]
    ltd.extraparams ≤ 0 && return logpdf(nnwparams, θ)
    invpriors = ltd.priors[2:end]
    invlogpdf = sum(
        logpdf(invpriors[j], θ[end - ltd.extraparams + j]) for j in 1:(ltd.extraparams)
    )
    return invlogpdf + logpdf(nnwparams, θ[1:(end - ltd.extraparams)])
end

@views function L2LossData(ltd::PDELogTargetDensity, θ)
    dataset = ltd.dataset
    dataset === nothing && return zero(eltype(θ))
    T = eltype(θ)
    sumt = zero(T)
    nnθ = θ[1:(end - ltd.extraparams)]
    offsets = _net_offsets(ltd.net_lengths)
    for (i, Φ) in enumerate(ltd.network_fns)
        σ = ltd.l2std[i]
        _is_valid_std(σ) || return T(-Inf)
        # A dependent variable without observations contributes no term.
        size(dataset[i], 1) == 0 && continue
        X = transpose(dataset[i][:, 2:end])
        y = dataset[i][:, 1]
        θi = nnθ[(offsets[i] + 1):offsets[i + 1]]
        pred = vec(Φ(collect(X), θi))
        sumt += logpdf(
            MvNormal(pred, Diagonal(abs2.(T(σ) .* ones(T, length(y))))),
            T.(y)
        )
    end
    return sumt
end

_net_offsets(lengths) = cumsum(vcat(0, lengths))

"""
Parse a `Differential(...)` tree into `(depvar_operation, Dict(iv => order), inner_term)`.
Symbolics 7 fuses `Differential(x)^n` into a single `Differential(x, n)` node carrying
an `order`, while mixed partials stay nested one `Differential` per level; both forms
are accumulated here.
"""
function _diff_spec(diff_term)
    orders = Dict{Any, Int}()
    t = unwrap(diff_term)
    while iscall(t) && operation(t) isa Differential
        op = operation(t)
        iv = unwrap(op.x)
        orders[iv] = get(orders, iv, 0) + (hasproperty(op, :order) ? Int(op.order) : 1)
        t = only(arguments(t))
    end
    iscall(t) || error("Dict_differentials term does not wrap a dependent variable: $diff_term")
    return operation(t), orders, t
end

"""
Shared setup for evaluating PDE residuals at arbitrary coordinate batches with the
trial networks: the depvar symbols, the independent-variable index of each coordinate
row, the estimated-parameter count, and the map from depvar operations to the index
of their network in `unique_networks`.
"""
function _point_eval_setup(pde_system, md, net_lengths)
    depvars = get_dvs(pde_system)
    depvar_syms = [Symbol(operation(unwrap(dv))) for dv in depvars]
    ivs = collect(get_ivs(pde_system))
    ps = collect(md.ps)
    nets = unique_networks(md.networks)
    net_of = Dict{Any, Int}()
    for (i, net) in enumerate(nets)
        op = unwrap(net.depvar)
        net_of[op] = i
        net_of[Symbol(op)] = i
    end
    for net in nets
        isequal(unwrap.(collect(net.args)), unwrap.(ivs)) || throw(
            ArgumentError(
                "observational datasets require every network's arguments to match " *
                    "the system independent variables in order"
            )
        )
    end
    return (;
        depvar_syms, depvar_calls = [unwrap(dv) for dv in depvars],
        depvar_set = Set(depvar_syms), nets, net_of, ps,
        ninv = md.disc.param_estim ? length(ps) : 0,
        iv_index = Dict(unwrap(iv) => i for (i, iv) in enumerate(ivs)),
        offsets = _net_offsets(net_lengths),
    )
end

function _net_index(net_of, dep_op)
    return get(net_of, unwrap(dep_op)) do
        get(net_of, Symbol(unwrap(dep_op))) do
            error("No trial network for dependent variable $dep_op")
        end
    end
end

function _shift_coords(Xbatch, dims, s)
    return map(CartesianIndices(Xbatch)) do idx
        idx[1] in dims ? Xbatch[idx] + s : Xbatch[idx] + zero(s)
    end
end

"""
Batched `n`-th coordinate derivative of `eval_at` along the direction that
shifts all coordinate rows in `dims` together, by nested `ForwardDiff`
coordinate AD. Every output column of `eval_at` depends only on its own
coordinate column, so one shared shift gives each column's derivative. The
coordinate duals nest inside the outer AdvancedHMC `ForwardDiff` seed on
`θ`, so weight gradients of the derivative are exact for differentiable
trial networks at any coordinate scale or offset.
"""
_batched_nth(eval_at, Xbatch, dims, ::Val{0}) = eval_at(Xbatch)

function _batched_nth(eval_at, Xbatch, dims, ::Val{N}) where {N}
    shifted = s -> _batched_nth(eval_at, _shift_coords(Xbatch, dims, s), dims, Val(N - 1))
    return ForwardDiff.derivative(shifted, zero(eltype(Xbatch)))
end

_batched_point_derivatives(eval_at, Xbatch, ::Tuple{}) = eval_at(Xbatch)

function _batched_point_derivatives(eval_at, Xbatch, dim_orders)
    (dims, order), remaining... = dim_orders
    inner = X -> _batched_point_derivatives(eval_at, X, remaining)
    return _batched_nth(inner, Xbatch, dims, order)
end

_opname(op) = op isa Union{Symbol, SymbolicUtils.BasicSymbolic} ? Symbol(op) :
    (op isa Function ? nameof(op) : nothing)

"""
Split the dependent-variable terms of an equation expression into `Differential`
subtrees and undifferentiated depvar calls, and collect the independent variables
that appear outside any dependent-variable term.
"""
function _eq_term_map(ex, depvar_set, iv_index)
    diffs = Any[]
    calls = Any[]
    freeivs = Any[]
    function _walk(term)
        t = unwrap(term)
        # Independent variables are matched before recursing: an array component
        # such as `x[1]` is itself a `getindex` call.
        if haskey(iv_index, t)
            # `x in ::Vector{Any}` on a symbolic x is a symbolic `in` node, not Bool.
            any(isequal(t), freeivs) || push!(freeivs, t)
            return nothing
        end
        iscall(t) || return nothing
        op = operation(t)
        if op isa Differential
            push!(diffs, t)
        elseif !iscall(op) && _opname(op) in depvar_set
            push!(calls, t)
        else
            foreach(_walk, arguments(t))
        end
        return nothing
    end
    _walk(ex)
    return diffs, calls, freeivs
end

"""
Coordinate batch for the arguments of a dependent-variable call: the data column of
each argument that is an independent variable, and a constant row for literal
coordinates such as `u(-10, t)`.
"""
function _term_coords(args, X, iv_index)
    n = size(X, 2)
    rows = map(args) do a
        k = get(iv_index, unwrap(a), nothing)
        k === nothing ? fill(_as_float(a), n) : X[k, :]
    end
    return reduce(vcat, (reshape(r, 1, :) for r in rows); init = zeros(0, n))
end

function _point_term_spec(term, X, setup)
    (; iv_index, net_of, nets) = setup
    if !(operation(term) isa Differential)
        ni = _net_index(net_of, operation(term))
        return (; ni, coords = _term_coords(arguments(term), X, iv_index), dim_orders = ())
    end

    dep_op, orders, inner = _diff_spec(term)
    ni = _net_index(net_of, dep_op)
    args = arguments(inner)
    coords = _term_coords(args, X, iv_index)
    # A symbolic argument follows its own variable, while a literal follows the network slot.
    directions = map(enumerate(args)) do (i, arg)
        get(iv_index, unwrap(arg)) do
            iv_index[unwrap(nets[ni].args[i])]
        end
    end
    dim_orders = reverse(Tuple((findall(==(iv_index[iv]), directions), Val(ord)) for (iv, ord) in orders))
    return (; ni, coords, dim_orders)
end

function _eval_point_term(spec, network_fns, nnθ, offsets)
    ni = spec.ni
    θi = nnθ[(offsets[ni] + 1):offsets[ni + 1]]
    Φ = network_fns[ni]
    f = X -> vec(Φ(X, θi))
    return _batched_point_derivatives(f, eltype(nnθ).(spec.coords), spec.dim_orders)
end

function _param_value(ics, p)
    v = get(ics, p, nothing)
    return _as_float(v === nothing ? getdefault(unwrap(p)) : v)
end

function _as_float(x)
    x = unwrap(x)
    if x isa Number
        return float(x)
    elseif SymbolicUtils.isconst(x)
        return float(SymbolicUtils.unwrap_const(x))
    else
        return float(Symbolics.value(x))
    end
end

"""
Build the NeuralPDE 6 data-quadrature / operator-masking likelihood.

At each observational row the canonical undifferentiated dependent-variable
call (the dependent variable at the full independent-variable arguments, as
in `u(x, t)`) is pinned to the observed value, while Differential terms are
evaluated from the trial network by coordinate AD. Every other distinct
dependent-variable call in a masked equation (for example `u(0, t)`) is
evaluated through the trial network at its own coordinates. Each PDE
residual at each data point is a `Normal(0, phynewstd[eq])` likelihood contribution.
"""
function build_data_quadrature(
        pde_system, Dict_differentials, dataset, network_fns, net_lengths, md
    )
    eqs = get_eqs(pde_system)
    setup = _point_eval_setup(pde_system, md, net_lengths)
    (; depvar_syms, depvar_set, iv_index, ninv, ps, offsets) = setup
    param_syms = [unwrap(p) for p in ps]
    ics = initial_conditions(md.pdesys)

    # Keys written with array calls such as `u(x)` match the expanded equations.
    Dict_differentials = Dict(
        expand_array_calls(term, md.pdesys) => placeholder
            for (term, placeholder) in Dict_differentials
    )
    eqs_masked = [SymbolicUtils.substitute(eq, Dict_differentials) for eq in eqs]
    canonical_calls = Dict(
        depvar_syms[i] => setup.depvar_calls[i] for i in eachindex(depvar_syms)
    )

    length(dataset) == length(depvar_syms) || throw(
        ArgumentError(
            "data quadrature requires one dataset per dependent variable"
        )
    )
    _check_dataset_shapes(dataset, length(iv_index), "dataset_pde")
    all(data -> isequal(data[:, 2:end], dataset[1][:, 2:end]), dataset) ||
        throw(ArgumentError("data quadrature requires matching coordinates across datasets"))
    n_rows = size(dataset[1], 1)
    depvar_vals = Dict(depvar_syms[i] => dataset[i][:, 1] for i in eachindex(depvar_syms))
    # `d × n` collocation matrix of independent-variable coordinates.
    coords = Matrix(transpose(dataset[1][:, 2:end]))

    diff_specs = Dict(
        unwrap(placeholder) => _point_term_spec(unwrap(term), coords, setup)
            for (term, placeholder) in Dict_differentials
    )
    placeholder_syms = collect(keys(diff_specs))
    # Bind every distinct dependent-variable call of each masked equation:
    # the canonical call takes the observed values, any other call (and any
    # unmasked Differential term) is evaluated by the trial network at its
    # own coordinates. Each term gets its own placeholder, so two calls to
    # the same dependent variable never collide in the generated function.
    residual_fns = map(enumerate(eqs_masked)) do (eq_i, eqm)
        expr = unwrap(eqm.lhs - eqm.rhs)
        diffs, calls, freeivs = _eq_term_map(expr, depvar_set, iv_index)
        terms = unique(vcat(calls, diffs))
        bindings = []
        subs = Dict{Any, Any}()
        for (k, term) in enumerate(terms)
            ph = unwrap(Symbolics.variable(Symbol(:dq_, eq_i, :_, k)))
            subs[term] = ph
            name = if operation(term) isa Differential
                nothing
            else
                _opname(operation(term))
            end
            binding = if name !== nothing && isequal(term, get(canonical_calls, name, nothing))
                (; ph, kind = :observed, name, spec = nothing)
            else
                (; ph, kind = :network, name, spec = _point_term_spec(term, coords, setup))
            end
            push!(bindings, binding)
        end
        expr_sub = isempty(subs) ? expr : SymbolicUtils.substitute(expr, subs)
        args = (
            placeholder_syms..., (b.ph for b in bindings)..., freeivs..., param_syms...,
        )
        rfn = Symbolics.build_function(expr_sub, args...; expression = Val{false})
        return (; rfn, freeivs, bindings)
    end

    function L2_loss2(θ, phynewstd)
        length(phynewstd) == length(eqs) || throw(
            ArgumentError(
                "`phynewstd` must contain one noise standard deviation per PDE equation"
            )
        )
        T = eltype(θ)
        all(_is_valid_std, phynewstd) || return T(-Inf)
        ll = zero(T)
        n_rows == 0 && return ll
        nnθ = view(θ, 1:(length(θ) - ninv))
        pvals = if ninv > 0
            ntuple(j -> θ[end - ninv + j], ninv)
        else
            ntuple(j -> T(_param_value(ics, ps[j])), length(ps))
        end
        Xbatch = T.(coords)

        diff_mat = map(placeholder_syms) do placeholder
            _eval_point_term(diff_specs[placeholder], network_fns, nnθ, offsets)
        end
        binding_mats = map(residual_fns) do residual
            map(residual.bindings) do b
                b.kind === :network ?
                    _eval_point_term(b.spec, network_fns, nnθ, offsets) : nothing
            end
        end

        for j in 1:n_rows
            dvals = ntuple(i -> diff_mat[i][j], length(placeholder_syms))
            for (eq_i, residual) in enumerate(residual_fns)
                uvals = ntuple(length(residual.bindings)) do i
                    b = residual.bindings[i]
                    b.kind === :observed ? T(depvar_vals[b.name][j]) :
                        binding_mats[eq_i][i][j]
                end
                r = residual.rfn(
                    dvals..., uvals...,
                    (Xbatch[iv_index[iv], j] for iv in residual.freeivs)..., pvals...
                )
                σ = phynewstd[eq_i]
                ll += logpdf(Distributions.Normal(zero(T), T(σ)), T(r))
            end
        end
        return ll
    end

    return L2_loss2
end

function _check_dataset_shapes(dataset, n_ivs, name)
    all(data -> data isa AbstractMatrix && size(data, 2) == n_ivs + 1, dataset) || throw(
        ArgumentError(
            "`$name` entries must be matrices whose columns are observed values followed " *
                "by all coordinates ($(n_ivs + 1) columns; a dependent variable without " *
                "observations is a `0 × $(n_ivs + 1)` matrix)"
        )
    )
    return nothing
end

function _validate_observational_dataset(dataset, n_depvars, n_ivs, name)
    dataset === nothing && return nothing
    length(dataset) == n_depvars || throw(
        ArgumentError(
            "`$name` must contain one matrix per dependent variable " *
                "($n_depvars), got $(length(dataset))"
        )
    )
    _check_dataset_shapes(dataset, n_ivs, name)
    return dataset
end

function _term_depvar_name(term)
    if operation(term) isa Differential
        dep_op, _, _ = _diff_spec(term)
        return _opname(dep_op)
    end
    return _opname(operation(term))
end

"""
Coordinate batch of one residual under the per-variable dataset mapping: the
coordinates of the variables appearing in the residual, with each shared
coordinate row kept once. Only coordinate columns are used; the value column
is a placeholder (observed values enter through `L2LossData` per variable).
"""
function _residual_coord_dataset(eq, dataset, setup)
    ex = unwrap(eq.lhs - eq.rhs)
    diffs, calls, _ = _eq_term_map(ex, setup.depvar_set, setup.iv_index)
    names = unique(filter(!isnothing, _term_depvar_name.(vcat(diffs, calls))))
    idxs = filter(!isnothing, [findfirst(==(name), setup.depvar_syms) for name in names])
    isempty(idxs) && (idxs = collect(eachindex(dataset)))
    coord_rows = unique(mapreduce(i -> dataset[i][:, 2:end], vcat, idxs); dims = 1)
    return hcat(zeros(size(coord_rows, 1)), coord_rows)
end

"""
Build the NeuralPDE 6 `datapde`/`databc` likelihood: each PDE and boundary residual is
also evaluated at the observational coordinates, with the trial network supplying
every dependent-variable term — undifferentiated calls directly and `Differential`
terms by coordinate AD. Datasets follow the per-variable mapping of
[`BayesianPINN`](@ref): matrix `i` holds the observations of dependent
variable `i`, and each residual is evaluated on the coordinates of the
variables it contains. Each residual batch is a
`Normal(0, phystd[eq])` (PDE equations) or `Normal(0, bcstd[eq])` (boundary
conditions) likelihood contribution. A residual whose dependent variables have no
observations (`0 × (n_ivs + 1)` matrices) contributes nothing.
"""
function build_physics_at_points(
        pde_system, dataset_pde, dataset_bc, network_fns, net_lengths, md,
        phystd, bcstd
    )
    setup = _point_eval_setup(pde_system, md, net_lengths)
    (; depvar_set, ps, ninv, iv_index, offsets) = setup
    param_syms = [unwrap(p) for p in ps]
    ics = initial_conditions(md.pdesys)

    function prep(eq, dataset_i, σ)
        coords = Matrix(transpose(dataset_i[:, 2:end]))
        ex = unwrap(eq.lhs - eq.rhs)
        diffs, calls, freeivs = _eq_term_map(ex, depvar_set, iv_index)
        terms = unique!(vcat(diffs, calls))
        phs = [unwrap(Symbolics.variable(Symbol(:dp_, k))) for k in eachindex(terms)]
        expr_sub = if isempty(terms)
            ex
        else
            SymbolicUtils.substitute(ex, Dict(terms .=> phs))
        end
        rfn = Symbolics.build_function(
            expr_sub, phs..., freeivs..., param_syms...; expression = Val{false}
        )
        specs = map(term -> _point_term_spec(term, coords, setup), terms)
        return (; rfn, specs, freeivs, coords, σ)
    end

    preps = []
    n_depvars = length(setup.depvar_syms)
    for (eqs, dataset, stds, name) in (
            (get_eqs(pde_system), dataset_pde, phystd, "dataset_pde"),
            (get_bcs(pde_system), dataset_bc, bcstd, "dataset_bc"),
        )
        dataset === nothing && continue
        # Per-variable matrices are the public mapping; a single shared
        # matrix and a per-equation list remain as coordinate-batch forms
        # when their counts cannot be per-variable.
        length(dataset) in (1, n_depvars, length(eqs)) || throw(
            ArgumentError(
                "dataset-point physics requires one dataset matrix per " *
                    "dependent variable, one shared dataset, or one dataset per equation"
            )
        )
        _check_dataset_shapes(dataset, length(iv_index), name)
        for (i, eq) in enumerate(eqs)
            data = if length(dataset) == n_depvars
                _residual_coord_dataset(eq, dataset, setup)
            elseif length(dataset) == 1
                only(dataset)
            else
                dataset[i]
            end
            push!(preps, prep(eq, data, stds[i]))
        end
    end

    function data_phys(θ)
        T = eltype(θ)
        ll = zero(T)
        nnθ = view(θ, 1:(length(θ) - ninv))
        pvals = if ninv > 0
            ntuple(j -> θ[end - ninv + j], ninv)
        else
            ntuple(j -> T(_param_value(ics, ps[j])), length(ps))
        end
        for p in preps
            # A residual of unobserved variables only has no points to evaluate.
            if size(p.coords, 2) == 0
                _is_valid_std(p.σ) || return T(-Inf)
                continue
            end
            termvals = map(p.specs) do spec
                _eval_point_term(spec, network_fns, nnθ, offsets)
            end
            X = T.(p.coords)
            rvec = map(1:size(X, 2)) do j
                p.rfn(
                    (termvals[k][j] for k in eachindex(termvals))...,
                    (X[iv_index[iv], j] for iv in p.freeivs)...,
                    pvals...
                )
            end
            ll += residual_logpdf(rvec, p.σ)
        end
        return ll
    end
    return data_phys
end

function _block_stds(blocks, phystd, bcstd)
    pde_i = 0
    bc_i = 0
    stds = Float64[]
    for b in blocks
        if b.kind == :pde
            pde_i += 1
            pde_i <= length(phystd) || error(
                "`phystd` length $(length(phystd)) is shorter than the number of PDE equations"
            )
            push!(stds, phystd[pde_i])
        elseif b.kind == :bc
            bc_i += 1
            bc_i <= length(bcstd) || error(
                "`bcstd` length $(length(bcstd)) is shorter than the number of boundary conditions"
            )
            push!(stds, bcstd[bc_i])
        else
            error("Unknown residual block kind $(b.kind)")
        end
    end
    return stds
end

function _merge_dataset(dataset_pde, dataset_bc)
    if dataset_bc === nothing && dataset_pde === nothing
        return nothing
    elseif dataset_bc === nothing
        return dataset_pde
    elseif dataset_pde === nothing
        return dataset_bc
    else
        # Both follow the per-variable mapping, so rows merge per variable.
        length(dataset_pde) == length(dataset_bc) || throw(
            ArgumentError(
                "PDE and boundary observational datasets must each contain " *
                    "one matrix per dependent variable"
            )
        )
        all(
            i -> size(dataset_pde[i], 2) == size(dataset_bc[i], 2),
            eachindex(dataset_pde)
        ) || throw(
            ArgumentError(
                "PDE and boundary observational datasets must have matching " *
                    "columns per dependent variable"
            )
        )
        return [vcat(dataset_pde[i], dataset_bc[i]) for i in eachindex(dataset_pde)]
    end
end

function _check_noise_scales(stds, name)
    all(_is_valid_std, stds) || throw(
        ArgumentError(
            "`$name` must contain finite, strictly positive standard deviations, got $stds"
        )
    )
    return nothing
end

function _saveat_grid(md, saveats)
    ivs = collect(get_ivs(md.pdesys))
    length(ivs) == length(saveats) || error(
        "Number of independent variables must match `saveats` inference discretization steps"
    )
    domains = get_domain(md.pdesys)
    dom_of = Dict{Any, Any}()
    for d in domains
        vars = unwrap(d.variables)
        vars = iscall(vars) && operation(vars) === tuple ? arguments(vars) : (vars,)
        for v in vars
            dom = d.domain
            lo = hasproperty(dom, :left) ? dom.left : DomainSets.infimum(dom)
            hi = hasproperty(dom, :right) ? dom.right : DomainSets.supremum(dom)
            dom_of[unwrap(v)] = (lo, hi)
        end
    end
    ranges = [
        begin
            lo, hi = dom_of[unwrap(iv)]
            range(float(lo), float(hi); step = float(saveats[i]))
        end
            for (i, iv) in enumerate(ivs)
    ]
    return ranges, ivs
end

function _product_coords(grids)
    # Always a `length(grids) × npoints` matrix, including a single-point
    # product (one element per axis), so the network input keeps its shape.
    cols = [vec(collect(pt)) for pt in Iterators.product(grids...)]
    return isempty(cols) ? zeros(eltype(first(grids)), length(grids), 0) : hcat(cols...)
end

function inference(samples, md, saveats, numensemble, ℓπ)
    ranges, ivs = _saveat_grid(md, saveats)
    nets = unique_networks(md.networks)
    ninv = ℓπ.extraparams
    samples = samples[(end - numensemble + 1):end]
    nnparams = length(samples[1]) - ninv
    estimnnparams = [Particles(reduce(hcat, samples)[i, :]) for i in 1:nnparams]
    estimated_params = if ninv == 0
        [nothing]
    else
        [Particles(reduce(hcat, samples)[i, :]) for i in (nnparams + 1):(nnparams + ninv)]
    end

    ensemblecurves = []
    timepoints = []
    offsets = _net_offsets(ℓπ.net_lengths)
    samplesn = reduce(hcat, samples)
    for net in md.networks
        arg_grids = [
            begin
                i = findfirst(iv -> isequal(unwrap(iv), unwrap(a)), ivs)
                ranges[i]
            end
                for a in net.args
        ]
        tp = _product_coords(arg_grids)
        push!(timepoints, tp)
        net_idx = findfirst(n -> isequal(unwrap(n.θ), unwrap(net.θ)), nets)
        Φ = ℓπ.network_fns[net_idx]
        k = net.output
        preds = [
            Φ(tp, samplesn[:, i][(offsets[net_idx] + 1):offsets[net_idx + 1]])[k:k, :]
                for i in axes(samplesn, 2)
        ]
        push!(ensemblecurves, Particles(reduce(vcat, preds)))
    end
    estimatedLuxparams = [
        estimnnparams[(offsets[i] + 1):offsets[i + 1]]
            for i in eachindex(nets)
    ]
    return ensemblecurves, estimatedLuxparams, estimated_params, timepoints
end

function _initial_coefficient(value, prior, parameter)
    isfinite(value) && isfinite(logpdf(prior, value)) && return value
    candidate = Float64(quantile(prior, 0.5))
    isfinite(candidate) && isfinite(logpdf(prior, candidate)) && return candidate
    throw(
        ArgumentError(
            "Cannot initialize estimated PDE parameter `$parameter`: its initial value and " *
                "prior median must provide at least one finite value with finite prior log density. " *
                "Set a valid PDESystem initial condition or choose a different prior in `param`."
        )
    )
end

"""
    ahmc_bayesian_pinn_pde(pde_system, discretization;
        draw_samples = 1000, bcstd = [0.01], l2std = [0.05], phystd = [0.05],
        priorsNNw = (0.0, 2.0), param = [], nchains = 1,
        Kernel = HMC(0.1, 30), Adaptorkwargs = (Adaptor = StanHMCAdaptor,
            Metric = DiagEuclideanMetric, targetacceptancerate = 0.8),
        Integratorkwargs = (Integrator = Leapfrog,), saveats = [1 / 10.0],
        numensemble = max(1, floor(Int, draw_samples / 3)), progress = false,
        verbose = false)

Bayesian inference for a ModelingToolkit `PDESystem` using the NeuralPDE 7
`PhysicsInformedNN` / `BayesianPINN` pipeline.

The log-density is built from the discretized `System`: each residual block is a
Gaussian likelihood over its collocation batch with noise std taken from `phystd`
(PDE equations) or `bcstd` (boundary conditions). When the `BayesianPINN` carries a
`dataset`, the PDE and boundary residuals are additionally evaluated at the dataset
coordinates — the `datapde`/`databc` terms of NeuralPDE 6 — with the same `phystd`/
`bcstd` noise levels, and the observed values enter as an `l2std` Gaussian on the
network output. Priors cover the array unknowns and, when `param_estim = true`, the
estimated PDE parameters in `param`.

`additional_loss` contributes only to the optional Adam warm start, not to the
sampled log-density, and collocation quadrature weights are ignored — every residual
point has equal weight in the likelihood. Observational datasets and
`Dict_differentials` require one single-output network per dependent variable, with
arguments matching the system independent variables in order. Observational
datasets hold one matrix per dependent variable (matrix `i` is the observations
of variable `i`), for both the PDE and boundary entries, independently of how
many equations or boundary conditions the system has; each residual is
evaluated on the coordinates of the variables it contains, and other counts
raise an `ArgumentError`. In a multi-variable dataset, a dependent variable
without observations is a `0 × (n_ivs + 1)` matrix. Coordinate columns follow
the packed scalar order of the independent variables: array arguments take one
column per component, `[arg₁; vec(arg₂); …]`, so `u(t, x)` with `x[1:2]` has
columns `[u, t, x[1], x[2]]`. Data quadrature additionally requires matching
coordinates across the per-variable matrices and one `phynewstd` per PDE
equation. Derivatives in both data terms use ForwardDiff coordinate AD
through the trial network, independently of the configured derivative method
used by the discretized `System` costs, so trial networks must be
differentiable by ForwardDiff.

## Positional Arguments

* `pde_system`: ModelingToolkit `PDESystem`.
* `discretization`: a [`BayesianPINN`](@ref) or [`PhysicsInformedNN`](@ref).

## Keyword Arguments

* `draw_samples`: Number of MCMC iterations passed to AdvancedHMC, at least 1. The
  sampler uses AdvancedHMC's default adaptation schedule and retains adaptation draws in
  `original.samples`.
* `bcstd`: noise std of each boundary-condition residual batch.
* `phystd`: noise std of each PDE residual batch.
* `l2std`: one observation noise standard deviation per dependent variable.
* `phynewstd`: noise std of the data-quadrature / operator-masking likelihood built
  from `Dict_differentials` (ignored when that keyword is `nothing`).
* `Dict_differentials`: optional `Dict` mapping Differential trees in the PDE to
  placeholder symbols; enables the NeuralPDE 6 data-quadrature likelihood that pins
  each canonical undifferentiated dependent-variable call (at the full
  independent-variable arguments) to the observations while evaluating
  derivatives and any other distinct dependent-variable call (such as
  `u(0, t)`) from the trial network at its own coordinates. Keys may use the
  declared array-argument calls, such as `Differential(x[1])(u(x))`.
* `priorsNNw`: `(mean, std)` of the isotropic Normal prior on network weights.
* `param`: prior distributions of estimated PDE parameters (`param_estim = true`).
  Each coefficient starts at its discretized initial value if both the value and its
  prior log density are finite, and otherwise at a finite prior median with finite
  prior log density.
* `nchains`: number of MCMC chains.
* `Kernel`, `Adaptorkwargs`, `Integratorkwargs`: AdvancedHMC sampling controls.
* `saveats`: grid spacing per independent variable for the ensemble solution.
* `numensemble`: trailing samples used for the ensemble / parameter estimates,
  between 1 and `draw_samples` (default a third of `draw_samples`, at least 1).
* `pretrain_iters`: Adam steps on the `OptimizationProblem` objective before each
  HMC chain (default `500` for forward problems, `0` when `param_estim = true`).
  Set to `0` to sample directly from the network initialization. The objective
  contains physics/BC residuals, not the data likelihood or priors. Inverse problems
  default to a cold start because this objective can favor degenerate parameter
  values. With explicit pretraining, estimated PDE parameters are reset to the same
  starting values selected by the `param` initialization rule before sampling.
* `progress`, `verbose`: AdvancedHMC verbosity.

The noise standard deviations in use (`phystd`, `bcstd`, `l2std` with a dataset,
`phynewstd` with `Dict_differentials`) and the std in `priorsNNw` must be finite and
strictly positive, and the `priorsNNw` mean finite; otherwise an `ArgumentError` is
thrown.

Returns a [`BPINNsolution`](@ref) (or a vector of them when `nchains > 1`).
"""
function NeuralPDE.ahmc_bayesian_pinn_pde(
        pde_system, discretization;
        draw_samples = 1000, bcstd = [0.01], l2std = [0.05], phystd = [0.05],
        phynewstd = [0.05], priorsNNw = (0.0, 2.0), param = [], nchains = 1,
        Kernel = HMC(0.1, 30), Adaptorkwargs = (
            Adaptor = StanHMCAdaptor,
            Metric = DiagEuclideanMetric, targetacceptancerate = 0.8,
        ),
        Integratorkwargs = (Integrator = Leapfrog,), saveats = [1 / 10.0],
        numensemble = max(1, floor(Int, draw_samples / 3)), Dict_differentials = nothing,
        pretrain_iters::Int = discretization.param_estim ? 0 : 500,
        progress = false, verbose = false
    )
    pinn = discretization isa BayesianPINN ? discretization.pinn : discretization
    dataset_pde, dataset_bc = if discretization isa BayesianPINN
        discretization.dataset
    else
        (nothing, nothing)
    end

    draw_samples ≥ 1 ||
        throw(ArgumentError("`draw_samples` must be at least 1, got $draw_samples"))
    1 ≤ numensemble ≤ draw_samples || throw(
        ArgumentError(
            "`numensemble` must be between 1 and `draw_samples` = $draw_samples, " *
                "got $numensemble"
        )
    )
    (isfinite(priorsNNw[1]) && _is_valid_std(priorsNNw[2])) || throw(
        ArgumentError(
            "`priorsNNw` must be a `(mean, std)` pair with a finite mean and a finite, " *
                "strictly positive std, got $priorsNNw"
        )
    )
    _check_noise_scales(phystd, "phystd")
    _check_noise_scales(bcstd, "bcstd")
    if dataset_pde !== nothing || dataset_bc !== nothing
        _check_noise_scales(l2std, "l2std")
    end
    Dict_differentials === nothing || _check_noise_scales(phynewstd, "phynewstd")

    prob = SciMLBase.discretize(pde_system, pinn; adtype = AutoForwardDiff())
    md = pinn_metadata(prob)
    # `md.pdesys` is the system that was discretized, with array arguments expanded to
    # their components; datasets are laid out against it.
    n_depvars = length(get_dvs(md.pdesys))
    n_ivs = length(get_ivs(md.pdesys))
    _validate_observational_dataset(dataset_pde, n_depvars, n_ivs, "dataset_pde")
    _validate_observational_dataset(dataset_bc, n_depvars, n_ivs, "dataset_bc")
    dataset = _merge_dataset(dataset_pde, dataset_bc)

    if pinn.param_estim && isempty(param)
        throw(
            ArgumentError(
                "`param` must contain prior distributions for the estimated PDE \
                parameters when `param_estim = true`."
            )
        )
    elseif pinn.param_estim && dataset === nothing
        throw(
            ArgumentError(
                "`dataset` must be set on the `BayesianPINN` discretization when \
                `param_estim = true`."
            )
        )
    elseif dataset !== nothing && length(l2std) != length(md.networks)
        error("L2 stds length must match number of dependent variables")
    end

    nets = unique_networks(md.networks)
    if (dataset !== nothing || Dict_differentials !== nothing) &&
            any(net -> net.noutputs > 1, nets)
        throw(
            ArgumentError(
                "observational datasets and `Dict_differentials` require one \
                single-output network per dependent variable; shared multi-output \
                chains are not supported."
            )
        )
    end
    net_lengths = Int[length(getdefault(net.θ)) for net in nets]
    n_nn = sum(net_lengths)
    ninv = length(param)

    # OptimizationProblem stores array unknowns as one flat `Vector`.
    initial_θ = collect(Float64, prob.u0)
    expected = n_nn + (pinn.param_estim ? length(md.ps) : 0)
    length(initial_θ) == expected || error(
        "OptimizationProblem u0 length $(length(initial_θ)) does not match expected $expected"
    )
    nparameters = length(initial_θ)
    ninv == (pinn.param_estim ? length(md.ps) : 0) || error(
        "`param` length $ninv does not match number of estimated PDE parameters $(length(md.ps))"
    )
    initial_coefficients = Float64[
        _initial_coefficient(initial_θ[n_nn + i], param[i], md.ps[i]) for i in 1:ninv
    ]
    initial_θ[(n_nn + 1):end] .= initial_coefficients

    phystd_f = Float64.(phystd)
    bcstd_f = Float64.(bcstd)
    stds = _block_stds(md.blocks, phystd_f, bcstd_f)
    # `observed` keeps each residual a single broadcast expression; `getu` would scalarize
    # the array into one statement per collocation point, which takes hours to compile
    # for ForwardDiff duals on grids of a few hundred points.
    sys = symbolic_container(prob)
    residual_fns = [observed(sys, b.residual) for b in md.blocks]
    l2std_f = Float64.(l2std)
    phynewstd_f = Float64.(phynewstd)

    priors = Distribution[
        MvNormal(
            priorsNNw[1] * ones(n_nn),
            Diagonal(abs2.(priorsNNw[2] .* ones(n_nn)))
        ),
    ]
    if ninv > 0
        append!(priors, param)
    end

    network_fns = map(nets) do net
        wrapper = getdefault(net.NN)
        return (X, θ) -> wrapper(X, θ)
    end

    L2_loss2 = if Dict_differentials === nothing
        nothing
    else
        dataset_pde === nothing && error(
            "`Dict_differentials` requires a PDE observational dataset on `BayesianPINN`"
        )
        build_data_quadrature(
            md.pdesys, Dict_differentials, dataset_pde, network_fns, net_lengths, md
        )
    end

    data_phys = if dataset_pde === nothing && dataset_bc === nothing
        nothing
    else
        build_physics_at_points(
            md.pdesys, dataset_pde, dataset_bc, network_fns, net_lengths, md,
            phystd_f, bcstd_f
        )
    end

    ℓπ = PDELogTargetDensity(
        nparameters, prob, residual_fns, stds, priors, ninv, dataset, l2std_f,
        network_fns, net_lengths, phynewstd_f, data_phys, L2_loss2
    )

    @assert nchains ≥ 1 "number of chains must be greater than or equal to 1"

    Adaptor = Adaptorkwargs[:Adaptor]
    Metric = Adaptorkwargs[:Metric]
    targetacceptancerate = Adaptorkwargs[:targetacceptancerate]
    function _run_chain(θ0)
        metric = Metric(nparameters)
        # Keep backend inference specific to ForwardDiff.
        hamiltonian = Hamiltonian(metric, ℓπ, Val(:ForwardDiff))
        if pretrain_iters > 0
            train_prob = remake(prob; u0 = θ0)
            tres = SciMLBase.solve(
                train_prob, Adam(0.01); maxiters = pretrain_iters
            )
            # `solve` on the PDEBase discretization wraps the result into a
            # `PDENoTimeSolution`, whose `u` is the depvar => grid dictionary; the raw
            # minimizer lives on `original_sol`.
            optsol = hasproperty(tres, :original_sol) ? tres.original_sol : tres
            θ0 = collect(Float64, optsol.u)
            θ0[(n_nn + 1):end] .= initial_coefficients
            if verbose
                @printf(
                    "Pretrain objective after %d Adam steps: %g\n",
                    pretrain_iters, optsol.objective
                )
            end
        end
        if verbose
            @printf("Current Physics Log-likelihood : %g\n", physics_loglikelihood(ℓπ, θ0))
            @printf("Current Prior Log-likelihood : %g\n", priorlogpdf(ℓπ, θ0))
            @printf(
                "Current SSE against dataset Log-likelihood : %g\n", L2LossData(ℓπ, θ0)
            )
        end
        initial_logdensity = LogDensityProblems.logdensity(ℓπ, θ0)
        isfinite(initial_logdensity) || throw(
            ArgumentError(
                "Bayesian PDE initial log density is $initial_logdensity. Check that the " *
                    "initial network and PDE coefficients produce finite residuals, the " *
                    "priors have finite log density there, and the noise scales are positive and finite."
            )
        )
        initial_ϵ = find_good_stepsize(hamiltonian, θ0)
        integrator = integratorchoice(Integratorkwargs, initial_ϵ)
        adaptor = adaptorchoice(
            Adaptor, MassMatrixAdaptor(metric),
            StepSizeAdaptor(targetacceptancerate, integrator)
        )
        kern = ahmc_kernel(Kernel, integrator)
        samples, stats = sample(
            hamiltonian, kern, θ0, draw_samples, adaptor;
            progress = progress, verbose = verbose
        )
        matrix_samples = hcat(samples...)
        mcmc_chain = MCMCChains.Chains(matrix_samples')
        fullsolution = BPINNstats(mcmc_chain, samples, stats)
        ensemblecurves, estimnnparams, estimated_params, timepoints = inference(
            samples, md, saveats, numensemble, ℓπ
        )
        return BPINNsolution(
            fullsolution, ensemblecurves, estimnnparams, estimated_params, timepoints
        )
    end

    if nchains != 1
        bpinnsols = Vector{Any}(undef, nchains)
        Threads.@threads for i in 1:nchains
            θ0 = vcat(randn(n_nn), initial_coefficients)
            bpinnsols[i] = _run_chain(θ0)
        end
        return bpinnsols
    else
        sol = _run_chain(initial_θ)
        if verbose
            @printf("Sampling Complete.\n")
            @printf(
                "Final Physics Log-likelihood : %g\n",
                physics_loglikelihood(ℓπ, sol.original.samples[end])
            )
            @printf(
                "Final Prior Log-likelihood : %g\n",
                priorlogpdf(ℓπ, sol.original.samples[end])
            )
            @printf(
                "Final SSE against dataset Log-likelihood : %g\n",
                L2LossData(ℓπ, sol.original.samples[end])
            )
        end
        return sol
    end
end
