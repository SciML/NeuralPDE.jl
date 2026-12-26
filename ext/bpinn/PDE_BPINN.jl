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
    return lp + physics_loglikelihood(ltd, θ) + L2LossData(ltd, θ)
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
    samplesn = reduce(hcat, samples[(end - numensemble + 1):end])
    nnparams = size(samplesn, 1) - ninv
    estimnnparams = [Particles(samplesn[i, :]) for i in 1:nnparams]
    estimated_params = if ninv == 0
        [nothing]
    else
        [Particles(samplesn[i, :]) for i in (nnparams + 1):size(samplesn, 1)]
    end

    ensemblecurves = []
    timepoints = []
    offsets = _net_offsets(ℓπ.net_lengths)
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
        rows = (offsets[net_idx] + 1):offsets[net_idx + 1]
        preds = [
            Φ(tp, samplesn[rows, i])[k:k, :]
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

# The start `discretize` would use for an estimated coefficient: an entry of the system's
# `initial_conditions` takes precedence over the coefficient's default metadata. `nothing`
# and `missing` are placeholders for "no value", not declared starts. Entries of
# `initial_conditions` are stored as symbolic constants, so unwrap before comparing.
function _declared_coefficient_start(initial_conditions, coefficient)
    value = if haskey(initial_conditions, coefficient)
        initial_conditions[coefficient]
    elseif hasdefault(coefficient)
        getdefault(coefficient)
    else
        nothing
    end
    value = unwrap_const(unwrap(value))
    return value === missing ? nothing : value
end

function _initial_coefficient(value, prior, parameter)
    value !== nothing && isfinite(value) && isfinite(logpdf(prior, value)) && return value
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

# Residuals may be undefined outside a coefficient's prior support and Adam is
# unconstrained, so only the network weights are optimized.
function _warm_start_problem(prob, θ0, n_nn)
    length(θ0) == n_nn && return remake(prob; u0 = θ0)
    coefficients = θ0[(n_nn + 1):end]
    objective = (weights, p) -> prob.f.f(vcat(weights, coefficients), p)
    return SciMLBase.OptimizationProblem(
        SciMLBase.OptimizationFunction(objective, AutoForwardDiff()), θ0[1:n_nn], prob.p
    )
end

"""
    ahmc_bayesian_pinn_pde(pde_system, discretization;
        draw_samples = 1000, bcstd = [0.01], l2std = [0.05], phystd = [0.05],
        priorsNNw = (0.0, 2.0), param = [], nchains = 1,
        Kernel = HMC(0.1, 30), Adaptorkwargs = (Adaptor = StanHMCAdaptor,
            Metric = DiagEuclideanMetric, targetacceptancerate = 0.8),
        Integratorkwargs = (Integrator = Leapfrog,), saveats = [1 / 10.0],
        numensemble = max(1, floor(Int, draw_samples / 3)),
        pretrain_iters = discretization.param_estim ? 0 : 500, progress = false,
        verbose = false)

Bayesian inference for a ModelingToolkit `PDESystem` using the NeuralPDE 7
`PhysicsInformedNN` / `BayesianPINN` pipeline.

The log-density is built from the discretized `System`: each residual block is a
Gaussian likelihood over its collocation batch with noise std taken from `phystd`
(PDE equations) or `bcstd` (boundary conditions). Measured values in the
[`BayesianPINN` dataset](@ref BayesianPINN) contribute a separate Gaussian likelihood
centered on the network predictions with noise std `l2std`. Priors cover the network
weights and, when `param_estim = true`, the estimated PDE parameters in `param`.

Each collocation residual contributes one Gaussian term with equal weight.
`additional_loss` contributes only to the optional Adam warm start. Observational
datasets require one single-output network per dependent variable, with arguments
matching the system independent variables in order.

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
* `priorsNNw`: `(mean, std)` of the isotropic Normal prior on network weights.
* `param`: prior distributions in the order of the estimated `PDESystem` parameters
  (`param_estim = true`). Each must be a `Distributions.ContinuousUnivariateDistribution`,
  since HMC cannot move between the points of a discrete support. The optimization
  problem is initialized at the prior median for coefficients with no model initial
  value: an absent `initial_conditions` entry and default, or an entry or default that
  is `missing` or `nothing`, which are placeholders treated as unset. The sampler also
  uses the prior median if a supplied value or its prior log density is nonfinite. Each
  fallback median must be finite with finite prior log density.
* `nchains`: number of MCMC chains.
* `Kernel`, `Adaptorkwargs`, `Integratorkwargs`: AdvancedHMC sampling controls.
* `saveats`: grid spacing per independent variable for the ensemble solution.
* `numensemble`: trailing samples used for the ensemble / parameter estimates,
  between 1 and `draw_samples` (default a third of `draw_samples`, at least 1).
* `pretrain_iters`: Adam steps on the `OptimizationProblem` objective before each
  HMC chain (default `500` for forward problems, `0` when `param_estim = true`).
  Set to `0` to sample directly from the network initialization. Warm starts keep
  the collocation batch shared by the HMC chains fixed. The objective contains
  physics/BC residuals, not the data likelihood or priors. Inverse problems
  default to a cold start. With explicit pretraining, Adam updates only the network
  weights, and the estimated PDE parameters stay at the starting values selected by
  the `param` initialization rule.
* `progress`, `verbose`: AdvancedHMC verbosity.

The standard deviations `phystd`, `bcstd`, `l2std` (when a dataset is supplied), and
the std in `priorsNNw` must be finite and strictly positive. The `priorsNNw` mean
must be finite. Invalid values raise an `ArgumentError`.

Returns a [`BPINNsolution`](@ref) (or a vector of them when `nchains > 1`).
"""
function NeuralPDE.ahmc_bayesian_pinn_pde(
        pde_system, discretization;
        draw_samples = 1000, bcstd = [0.01], l2std = [0.05], phystd = [0.05],
        priorsNNw = (0.0, 2.0), param = [], nchains = 1,
        Kernel = HMC(0.1, 30), Adaptorkwargs = (
            Adaptor = StanHMCAdaptor,
            Metric = DiagEuclideanMetric, targetacceptancerate = 0.8,
        ),
        Integratorkwargs = (Integrator = Leapfrog,), saveats = [1 / 10.0],
        numensemble = max(1, floor(Int, draw_samples / 3)),
        pretrain_iters::Int = discretization.param_estim ? 0 : 500,
        progress = false, verbose = false
    )
    pinn = discretization isa BayesianPINN ? discretization.pinn : discretization
    pinn.boundary_policy == :penalty || throw(
        ArgumentError(
            "Bayesian PDE sampling requires `boundary_policy = :penalty` for Gaussian boundary likelihoods."
        )
    )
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

    ninv = length(param)
    if pinn.param_estim && isempty(param)
        throw(
            ArgumentError(
                "`param` must contain prior distributions for the estimated PDE \
                parameters when `param_estim = true`."
            )
        )
    end
    ps = pinn.param_estim ? get_ps(pde_system) : ()
    ps isa SciMLBase.NullParameters && (ps = ())
    ninv == length(ps) || error(
        "`param` length $ninv does not match number of estimated PDE parameters $(length(ps))"
    )
    for (coefficient, prior) in zip(ps, param)
        prior isa Distributions.ContinuousUnivariateDistribution || throw(
            ArgumentError(
                "The prior of estimated PDE parameter `$coefficient` must be a continuous " *
                    "univariate distribution, got $prior"
            )
        )
    end
    p = if pinn.param_estim
        ics = initial_conditions(pde_system)
        [
            coefficient => _initial_coefficient(nothing, prior, coefficient)
                for (coefficient, prior) in zip(ps, param)
                if _declared_coefficient_start(ics, coefficient) === nothing
        ]
    else
        ()
    end
    if pretrain_iters > 0 && pinn.resampling
        # Warm starts share their collocation parameters with the HMC likelihood.
        pinn = PhysicsInformedNN(
            pinn.chain, pinn.strategy, pinn.init_params, pinn.rng, pinn.init_rng,
            pinn.rng_lock, pinn.derivative, pinn.param_estim, pinn.additional_loss,
            pinn.boundary_policy, pinn.integral_alg, pinn.eval_points, false
        )
    end
    prob = SciMLBase.discretize(pde_system, pinn; adtype = AutoForwardDiff(), p)
    md = pinn_metadata(prob)
    # `md.pdesys` is the system that was discretized, with array arguments expanded to
    # their components; datasets are laid out against it.
    n_depvars = length(get_dvs(md.pdesys))
    ivs = unwrap.(collect(get_ivs(md.pdesys)))
    n_ivs = length(ivs)
    _validate_observational_dataset(dataset_pde, n_depvars, n_ivs, "dataset_pde")
    _validate_observational_dataset(dataset_bc, n_depvars, n_ivs, "dataset_bc")
    dataset = _merge_dataset(dataset_pde, dataset_bc)

    if pinn.param_estim && dataset === nothing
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
    if dataset !== nothing
        any(net -> net.noutputs > 1, nets) && throw(
            ArgumentError(
                "observational datasets require one single-output network per dependent variable."
            )
        )
        all(net -> isequal(unwrap.(collect(net.args)), ivs), nets) || throw(
            ArgumentError(
                "observational datasets require every network's arguments to match " *
                    "the system independent variables in order"
            )
        )
    end
    net_lengths = Int[length(getdefault(net.θ)) for net in nets]
    n_nn = sum(net_lengths)

    # OptimizationProblem stores array unknowns as one flat `Vector`.
    initial_θ = collect(Float64, prob.u0)
    expected = n_nn + ninv
    length(initial_θ) == expected || error(
        "OptimizationProblem u0 length $(length(initial_θ)) does not match expected $expected"
    )
    nparameters = length(initial_θ)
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

    ℓπ = PDELogTargetDensity(
        nparameters, prob, residual_fns, stds, priors, ninv, dataset, l2std_f,
        network_fns, net_lengths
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
            tres = SciMLBase.solve(
                _warm_start_problem(prob, θ0, n_nn), Adam(0.01); maxiters = pretrain_iters
            )
            # `solve` on the PDEBase discretization wraps the result into a
            # `PDENoTimeSolution`, whose `u` is the depvar => grid dictionary; the raw
            # minimizer lives on `original_sol`.
            optsol = hasproperty(tres, :original_sol) ? tres.original_sol : tres
            θ0 = vcat(collect(Float64, optsol.u), initial_coefficients)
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
