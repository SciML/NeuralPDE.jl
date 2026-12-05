"""
    NeuralPDEAlgorithm

Abstract supertype for NeuralPDE's ODE algorithms. A concrete subtype must
provide the corresponding `SciMLBase.__solve` method for an
`SciMLBase.AbstractODEProblem` and return a solution supporting the SciMLBase
callable-solution interface.

# Fields

This abstract type has no fields. Concrete algorithms define the solver
configuration consumed by their `SciMLBase.__solve` method.

# Extension Rules

Implement `SciMLBase.__solve(prob::SciMLBase.AbstractODEProblem, alg::MyAlgorithm;
kwargs...)` and return a SciMLBase solution. Define
`SciMLBase.allowscomplex(::MyAlgorithm)` when the algorithm supports complex-valued
training and interpolation. This is a developer interface; users should select a
concrete algorithm such as [`NNODE`](@ref) or [`PINOODE`](@ref).

# Example

```julia
using SciMLBase: AbstractODEProblem, ReturnCode, build_solution

struct MyAlgorithm <: NeuralPDE.NeuralPDEAlgorithm end

function SciMLBase.__solve(
        prob::SciMLBase.AbstractODEProblem, ::MyAlgorithm; kwargs...
    )
    t = collect(prob.tspan)
    u = fill(prob.u0, length(t))
    return build_solution(prob, MyAlgorithm(), t, u;
        dense = false, retcode = ReturnCode.Success)
end
```
"""
abstract type NeuralPDEAlgorithm <: SciMLBase.AbstractODEAlgorithm end

"""
    NNODE(chain, opt, init_params = nothing; strategy = nothing, adtype = nothing,
        autodiff = adtype isa AutoReactant, batch = true, ode_batch_eval = false,
        param_estim = false, additional_loss = nothing, dataset = [], estim_collocate = false,
        kwargs...)

Algorithm for solving ordinary differential equations using a neural network. This is a
specialization of the physics-informed neural network which is used as a solver for a
standard `ODEProblem`.

!!! warning

    Note that NNODE only supports ODEs which are written in the out-of-place form, i.e.
    `du = f(u,p,t)`, and not `f(du,u,p,t)`. If not declared out-of-place, then the NNODE
    will exit with an error.

## Positional Arguments

* `chain`: A neural network architecture, defined as a `Lux.AbstractLuxLayer` or
           `Flux.Chain`. `Flux.Chain` will be converted to `Lux` using
           `adapt(FromFluxAdaptor(), chain)`.
* `opt`: The optimizer to train the neural network.
* `init_params`: The initial parameter of the neural network. By default, this is `nothing`
                 which thus uses the random initialization provided by the neural network
                 library.

## Keyword Arguments

* `additional_loss`: A function additional_loss(phi, θ) where phi are the neural network
                     trial solutions, θ are the weights of the neural network(s).
* `dataset`: Is either an empty Vector or a nested Vector of the form `[x̂, t, W]` where `x̂` are dependant variable observations, `t` are time points and `W` are quadrature weights for domain.
             The dataset is used to compute a L2 loss against the data and also for the Data Quadrature loss function.
             For multiple dependant variables, there will be multiple vectors with the last two vectors in dataset still being for `t`, `W`.
             Is empty by default assuming a forward problem is being solved.
* `adtype`: The AD backend for the gradient of the loss with respect to the network
            parameters. `nothing` (default) uses `AutoForwardDiff()` for `QuadratureTraining`
            and `AutoZygote()` otherwise; any other backend is passed to `OptimizationFunction`.
            `AutoReactant()` (requires `using OptimizationReactant`) compiles the loss and its
            gradient with Reactant. It supports forward problems with `GridTraining` and
            `batch = true`, with a pointwise or batched (`ode_batch_eval = true`) right-hand side
            and real or complex states; `p` may be omitted or a number, array, `Tuple` or
            `NamedTuple`, and `f` must be traceable by Reactant. Other strategies, `batch = false`, `param_estim`, `dataset`,
            `estim_collocate`, `additional_loss` and `tstops` throw an `ArgumentError`. On GPUs
            Reactant may run Float32 matrix products in reduced precision; wrap `solve` in
            `Reactant.with_config(; dot_general_precision = Reactant.PrecisionConfig.HIGHEST)`
            to request full precision.
* `autodiff`: The switch between automatic and numerical differentiation for the derivative
              with respect to time in the loss function. Defaults to `true` with
              `adtype = AutoReactant()`: the derivatives at all grid points are then one
              forward-mode JVP of the network applied to the whole grid with an all-ones tangent.
              This equals the pointwise derivatives when the samples of a batch are independent:
              column `i` of `chain` applied to the batch `[t₁ … tₙ]` must equal `chain` applied
              to `[tᵢ]` alone (not the case for layers that mix the batch, such as batch
              normalization in training mode). Otherwise defaults to `false` (forward
              differences).
* `batch`: The batch size for the loss computation. Defaults to `true`, means the neural
           network is applied at a row vector of values `t` simultaneously, i.e. it's the
           batch size for the neural network evaluations. This requires a neural network
           compatible with batched data. `false` means which means the application of the
           neural network is done at individual time points one at a time. This is not
           applicable to `QuadratureTraining` where `batch` is passed in the `strategy`
           which is the number of points it can parallelly compute the integrand.
           With `batch = true` and `autodiff = false`, the forward difference shifts all
           time points of the batch at once; it approximates the pointwise derivatives if
           the samples of a batch are independent (see `autodiff`).
* `ode_batch_eval`: Whether the ODE right-hand side accepts batched state and time arrays.
                    Defaults to `false`. With the default `adtype`, `GridTraining`,
                    `StochasticTraining` and `WeightedIntervalTraining` with `batch = true`
                    switch to batched evaluation automatically when the parameters are on a
                    GPU. With `adtype = AutoReactant()`, the right-hand side is evaluated
                    pointwise unless `ode_batch_eval = true`, on every Reactant backend.
* `param_estim`: Boolean to indicate whether parameters of the differential equations are
                 learnt along with parameters of the neural network.
* `strategy`: The training strategy used to choose the points for the evaluations.
              Default of `nothing` means that `QuadratureTraining` with QuadGK is used if no
              `dt` is given, and `GridTraining` is used with `dt` if given.
* `estim_collocate`: A boolean value to indicate whether to use the Data Quadrature loss function or not. This is only relevant for ODE parameter estimation.
* `kwargs`: Extra keyword arguments are splatted to the Optimization.jl `solve` call.

## Examples

```julia
u0 = [1.0, 1.0]
ts = [t for t in 1:100]
(u_, t_) = (analytical_func(ts), ts)
function additional_loss(phi, θ)
    return sum(sum(abs2, [phi(t, θ) for t in t_] .- u_)) / length(u_)
end
alg = NNODE(chain, opt, additional_loss = additional_loss)
```

```julia
f(u,p,t) = cos(2pi*t)
tspan = (0.0, 1.0)
u0 = 0.0
prob = ODEProblem(linear, u0 ,tspan)
chain = Lux.Chain(Lux.Dense(1, 5, Lux.σ), Lux.Dense(5, 1))
opt = OptimizationOptimisers.Adam(0.1)
sol = solve(prob, NNODE(chain, opt), verbose = true, abstol = 1e-10, maxiters = 200)
```

## Solution Notes

Note that the solution is evaluated at fixed time points according to standard output
handlers such as `saveat` and `dt`. However, the neural network is a fully continuous
solution so `sol(t)` is an accurate interpolation (up to the neural network training
result). In addition, the `OptimizationSolution` is returned as `sol.k` for further
analysis.

## References

Lagaris, Isaac E., Aristidis Likas, and Dimitrios I. Fotiadis. "Artificial neural networks
for solving ordinary and partial differential equations." IEEE Transactions on Neural
Networks 9, no. 5 (1998): 987-1000.
"""
@concrete struct NNODE <: NeuralPDEAlgorithm
    chain <: AbstractLuxLayer
    opt
    init_params
    autodiff::Bool
    batch
    ode_batch_eval::Bool
    strategy <: Union{Nothing, AbstractTrainingStrategy}
    adtype
    param_estim
    additional_loss <: Union{Nothing, Function}
    dataset <: Union{Vector, Vector{<:Vector{<:AbstractFloat}}}
    estim_collocate::Bool
    kwargs
end

function NNODE(
        chain, opt, init_params = nothing; strategy = nothing, adtype = nothing,
        autodiff = adtype isa AutoReactant, batch = true, ode_batch_eval = false,
        param_estim = false, additional_loss = nothing, dataset = [], estim_collocate = false,
        kwargs...
    )
    chain isa AbstractLuxLayer || (chain = FromFluxAdaptor()(chain))
    return NNODE(
        chain, opt, init_params, autodiff, batch, ode_batch_eval,
        strategy, adtype, param_estim, additional_loss, dataset, estim_collocate, kwargs
    )
end

"""
    ODEPhi(chain::Lux.AbstractLuxLayer, t, u0, st)

Internal struct, used for representing the ODE solution as a neural network in a form that
respects boundary conditions, i.e. `phi(t) = u0 + t*NN(t)`.
"""
@concrete struct ODEPhi
    u0
    t0
    smodel <: StatefulLuxLayer
end

function ODEPhi(model::AbstractLuxLayer, t0::Number, u0, st)
    return ODEPhi(u0, t0, StatefulLuxLayer{true}(model, nothing, st))
end

function generate_phi_θ(chain::AbstractLuxLayer, t, u0, ::Nothing)
    θ, st = LuxCore.setup(Random.default_rng(), chain)
    return ODEPhi(chain, t, u0, st), θ
end

function generate_phi_θ(chain::AbstractLuxLayer, t, u0, init_params)
    st = LuxCore.initialstates(Random.default_rng(), chain)
    return ODEPhi(chain, t, u0, st), init_params
end

function (f::ODEPhi)(t, θ)
    dev = safe_get_device(θ)
    return f(dev, safe_expand(dev, t), θ)
end

function (f::ODEPhi{<:Number})(dev, t::Number, θ)
    res = only(cdev(f.smodel(dev([t]), θ.depvar)))
    return f.u0 + (t - f.t0) * res
end

function (f::ODEPhi{<:Number})(_, t::AbstractVector, θ)
    return f.u0 .+ (t' .- f.t0) .* f.smodel(t', θ.depvar)
end

(f::ODEPhi)(dev, t::Number, θ) = dev(f.u0) .+ (t .- f.t0) .* f.smodel(dev([t]), θ.depvar)

function (f::ODEPhi)(dev, t::AbstractVector, θ)
    return dev(f.u0) .+ (t' .- f.t0) .* f.smodel(t', θ.depvar)
end
"""
    ode_dfdx(phi, t, θ, autodiff)

Computes u' using either forward-mode automatic differentiation or numerical differentiation.
"""
function ode_dfdx end

function ode_dfdx(phi::ODEPhi, t, θ, autodiff::Bool)
    if autodiff
        t isa Number && return ForwardDiff.derivative(Base.Fix2(phi, θ), t)
        return ForwardDiff.jacobian(Base.Fix2(phi, θ), t)
    end
    ϵ = sqrt(max(eps(eltype(t)), eps(real(eltype(θ)))))
    return (phi(t .+ ϵ, θ) .- phi(t, θ)) ./ ϵ
end

abstract type AbstractBatchedRHS end

struct BatchedRHS{F} <: AbstractBatchedRHS
    f::F
end

@inline (rhs::BatchedRHS)(u, p, t) = rhs.f(u, p, t)

"""
    inner_loss(phi, f, autodiff, t, θ, p, param_estim)

Simple L2 inner loss at a time `t` with parameters `θ` of the neural network.
"""
function inner_loss end

function inner_loss(
        phi::ODEPhi{<:Number}, f::AbstractBatchedRHS, autodiff::Bool,
        ts::AbstractVector, θ, p, param_estim::Bool
    )
    p_ = param_estim ? θ.p : p
    dev = safe_get_device(θ)

    out_matrix = phi(dev, ts, θ)
    out = vec(out_matrix)
    fs = vec(f(out, p_, ts))

    dxdtguess = if autodiff
        vec(ode_dfdx(phi, ts, θ, true))
    else
        ϵ = sqrt(max(eps(eltype(ts)), eps(real(eltype(θ)))))
        vec((phi(dev, ts .+ ϵ, θ) .- out_matrix) ./ ϵ)
    end

    length(fs) == length(dxdtguess) ||
        throw(
        DimensionMismatch(
            "Batched scalar RHS returned $(length(fs)) values; " *
                "expected $(length(dxdtguess))."
        )
    )

    return sum(abs2, fs .- dxdtguess) / length(ts)
end

function inner_loss(
        phi::ODEPhi, f::AbstractBatchedRHS, autodiff::Bool,
        ts::AbstractVector, θ, p, param_estim::Bool
    )
    p_ = param_estim ? θ.p : p
    dev = safe_get_device(θ)

    out = phi(dev, ts, θ)
    fs = f(out, p_, ts)

    dxdtguess = if autodiff
        ode_dfdx(phi, ts, θ, true)
    else
        ϵ = sqrt(max(eps(eltype(ts)), eps(real(eltype(θ)))))
        (phi(dev, ts .+ ϵ, θ) .- out) ./ ϵ
    end

    size(fs) == size(dxdtguess) ||
        throw(
        DimensionMismatch(
            "Batched RHS returned size $(size(fs)); expected $(size(dxdtguess))."
        )
    )
    return sum(abs2, fs .- dxdtguess) / length(ts)
end


function inner_loss(phi::ODEPhi, f, autodiff::Bool, t::Number, θ, p, param_estim::Bool)
    p_ = param_estim ? θ.p : p
    return sum(abs2, ode_dfdx(phi, t, θ, autodiff) .- f(phi(t, θ), p_, t))
end

function inner_loss(
        phi::ODEPhi, f, autodiff::Bool, t::AbstractVector, θ, p, param_estim::Bool
    )
    p_ = param_estim ? θ.p : p
    out = phi(t, θ)
    fs = if phi.u0 isa Number
        reduce(hcat, [f(out[i], p_, tᵢ) for (i, tᵢ) in enumerate(t)])
    else
        reduce(hcat, [f(out[:, i], p_, tᵢ) for (i, tᵢ) in enumerate(t)])
    end
    dxdtguess = ode_dfdx(phi, t, θ, autodiff)
    return sum(abs2, fs .- dxdtguess) / length(t)
end

"""
    generate_loss(strategy, phi, f, autodiff, tspan, p, batch, param_estim)

Representation of the loss function, parametric on the training strategy `strategy`.
"""
function generate_loss(
        strategy::QuadratureTraining, phi, f, autodiff::Bool, tspan, p,
        batch, ode_batch_eval, param_estim::Bool
    )
    integrand(t::Number, θ) = abs2(inner_loss(phi, f, autodiff, t, θ, p, param_estim))

    function integrand(ts, θ)
        return [abs2(inner_loss(phi, f, autodiff, t, θ, p, param_estim)) for t in ts]
    end

    function loss(θ, _)
        intf = BatchIntegralFunction(integrand, max_batch = strategy.batch)
        intprob = IntegralProblem(intf, (tspan[1], tspan[2]), θ)
        sol = solve(
            intprob, strategy.quadrature_alg; strategy.abstol,
            strategy.reltol, strategy.maxiters
        )
        return sol.u
    end

    return loss
end

"""
    reactant_loss(phi, f, autodiff, ts, θ, p, batched)

Residual loss on a traced grid `ts`, used with `adtype = AutoReactant()`. Implemented in
`NeuralPDEReactantExt`.
"""
function reactant_loss end

function generate_loss(
        strategy::GridTraining, phi, f, autodiff::Bool, tspan, p, batch, ode_batch_eval,
        param_estim::Bool; adtype = nothing
    )
    # The grid is then the optimization parameter: a traced input of the compiled loss.
    adtype isa AutoReactant &&
        return (θ, ts) -> reactant_loss(phi, f, autodiff, ts, θ, p, ode_batch_eval)
    ts = collect(tspan[1]:(strategy.dx):tspan[2])
    autodiff && throw(ArgumentError("autodiff not supported for GridTraining."))
    if batch
        return (θ, _) -> begin
            dev = safe_get_device(θ)
            batch_f = ode_batch_eval || dev != cdev ? BatchedRHS(f) : f
            inner_loss(phi, batch_f, autodiff, safe_expand(dev, ts), θ, p, param_estim)
        end
    else
        return (θ, _) -> sum([inner_loss(phi, f, autodiff, t, θ, p, param_estim) for t in ts])
    end
end

function generate_loss(
        strategy::StochasticTraining, phi, f, autodiff::Bool, tspan, p,
        batch, ode_batch_eval, param_estim::Bool
    )
    autodiff && throw(ArgumentError("autodiff not supported for StochasticTraining."))
    return (
        θ,
        _,
    ) -> begin
        T = promote_type(eltype(tspan[1]), eltype(tspan[2]))
        ts = (tspan[2] - tspan[1]) .* rand(T, strategy.points) .+ tspan[1]
        if batch
            dev = safe_get_device(θ)
            ts = safe_expand(dev, ts)
            batch_f = ode_batch_eval || dev != cdev ? BatchedRHS(f) : f
            inner_loss(phi, batch_f, autodiff, ts, θ, p, param_estim)
        else
            sum([inner_loss(phi, f, autodiff, t, θ, p, param_estim) for t in ts])
        end
    end
end

function generate_loss(
        strategy::WeightedIntervalTraining, phi, f, autodiff::Bool, tspan, p,
        batch, ode_batch_eval, param_estim::Bool
    )
    autodiff && throw(ArgumentError("autodiff not supported for WeightedIntervalTraining."))
    minT, maxT = tspan
    weights = strategy.weights ./ sum(strategy.weights)
    N = length(weights)
    difference = (maxT - minT) / N

    ts = eltype(difference)[]
    for (index, item) in enumerate(weights)
        temp_data = rand(1, trunc(Int, strategy.points * item)) .* difference .+ minT .+
            ((index - 1) * difference)
        append!(ts, temp_data)
    end

    if batch
        return (θ, _) -> begin
            dev = safe_get_device(θ)
            batch_f = ode_batch_eval || dev != cdev ? BatchedRHS(f) : f
            inner_loss(phi, batch_f, autodiff, safe_expand(dev, ts), θ, p, param_estim)
        end
    else
        return (θ, _) -> sum([inner_loss(phi, f, autodiff, t, θ, p, param_estim) for t in ts])
    end
end

function evaluate_tstops_loss(phi, f, autodiff::Bool, tstops, p, batch, param_estim::Bool)
    batch && return (θ, _) -> inner_loss(phi, f, autodiff, tstops, θ, p, param_estim)
    return (
        θ, _,
    ) -> sum(
        [
            inner_loss(phi, f, autodiff, t, θ, p, param_estim)
                for t in tstops
        ]
    )
end

function generate_loss(::QuasiRandomTraining, phi, f, autodiff::Bool, tspan)
    error("QuasiRandomTraining is not supported by NNODE since it's for high dimensional \
           spaces only. Use StochasticTraining instead.")
end

"""
L2 loss (needed for ODE parameter estimation).
"""
function generate_L2lossData(dataset, phi, n_output)
    isempty(dataset) && return 0
    return (
        θ,
        _,
    ) -> sum(
        sum(abs2, phi(dataset[end - 1], θ)[i, :] .- dataset[i])
            for i in 1:n_output
    )
end

"""
Data Quadrature loss function (provides very accurate solution, parameter estimates and a method for algorithmic sampling of a minimal set of data points for Inverse problems).
"""
function generate_L2loss2(f, autodiff, dataset, phi, n_output)
    isempty(dataset) && return 0
    t = dataset[end - 1]
    û = dataset[1:(end - 2)]
    quadrature_weights = dataset[end]

    return function L2loss2(θ, _)
        nnsol = ode_dfdx(phi, t, θ, autodiff)
        ode_params = θ.p

        physsol = if n_output == 1
            [f(û[1][i], ode_params, tᵢ) for (i, tᵢ) in enumerate(t)]
        else
            [
                f([û[j][i] for j in 1:(length(dataset) - 2)], ode_params, tᵢ)
                    for (i, tᵢ) in enumerate(t)
            ]
        end
        # form of NN output matrix output dim x n
        deri_physsol = reduce(hcat, physsol)

        # Quadrature is applied on timewise losses
        # Gridtraining/trapezoidal rule quadrature_weights is dt.*ones(T, length(t))
        return sum(
            sum(abs2.(nnsol[i, :] .- deri_physsol[i, :]) .* quadrature_weights)
                for i in 1:n_output
        )
    end
end

@concrete struct NNODEInterpolation
    phi <: ODEPhi
    θ
end

(f::NNODEInterpolation)(t, ::Nothing, ::Type{Val{0}}, p, continuity) = f.phi(t, f.θ)
(f::NNODEInterpolation)(t, idxs, ::Type{Val{0}}, p, continuity) = f.phi(t, f.θ)[idxs]

function (f::NNODEInterpolation)(t::Vector, ::Nothing, ::Type{Val{0}}, p, continuity)
    out = f.phi(t, f.θ)
    return DiffEqArray([out[:, i] for i in axes(out, 2)], t)
end

function (f::NNODEInterpolation)(t::Vector, idxs, ::Type{Val{0}}, p, continuity)
    out = f.phi(t, f.θ)
    return DiffEqArray([out[idxs, i] for i in axes(out, 2)], t)
end

SciMLBase.interp_summary(::NNODEInterpolation) = "Trained neural network interpolation"
SciMLBase.allowscomplex(::NNODE) = true

function check_reactant_scope(alg::NNODE, dt, tstops)
    # The strategy that __solve will use: strategy = nothing means GridTraining(dt) if dt is given.
    grid = alg.strategy isa GridTraining || (alg.strategy === nothing && dt !== nothing)
    unsupported = String[]
    grid || push!(unsupported, "strategy other than GridTraining")
    alg.batch === true || push!(unsupported, "batch = $(alg.batch)")
    alg.param_estim && push!(unsupported, "param_estim = true")
    isempty(alg.dataset) || push!(unsupported, "dataset")
    alg.estim_collocate && push!(unsupported, "estim_collocate = true")
    alg.additional_loss === nothing || push!(unsupported, "additional_loss")
    tstops === nothing || push!(unsupported, "tstops")
    isempty(unsupported) && return nothing
    throw(
        ArgumentError(
            "NNODE with adtype = AutoReactant() supports forward problems with GridTraining " *
                "and batch = true; unsupported here: " * join(unsupported, ", ") * "."
        )
    )
end

# `solve` merges an empty `CallbackSet` into the `__solve` keyword arguments; anything
# else cannot be honored because these solvers train a network instead of integrating.
function check_no_integrator_callback(callback, solver::String)
    callback === nothing && return nothing
    callback isa SciMLBase.CallbackSet && isempty(callback.continuous_callbacks) &&
        isempty(callback.discrete_callbacks) && return nothing
    return error("$solver does not support DiffEq callbacks")
end

function SciMLBase.__solve(
        prob::SciMLBase.AbstractODEProblem,
        alg::NNODE,
        args...;
        dt = nothing,
        timeseries_errors = true,
        save_everystep = true,
        adaptive = false,
        abstol = 1.0f-6,
        reltol = 1.0f-3,
        verbose = false,
        saveat = nothing,
        maxiters = nothing,
        tstops = nothing,
        callback = nothing
    )
    check_no_integrator_callback(callback, "NNODE")
    verbosity = neuralpde_verbosity(verbose)
    reactant = alg.adtype isa AutoReactant
    reactant && check_reactant_scope(alg, dt, tstops)
    (; u0, tspan, f, p) = prob
    t0 = tspan[1]
    # add estim_collocate, dataset (or nothing) in NNODE
    (;
        param_estim, estim_collocate, dataset, chain, opt, autodiff,
        init_params, batch, ode_batch_eval, additional_loss, estim_collocate,
    ) = alg

    phi, init_params = generate_phi_θ(chain, t0, u0, init_params)

    (recursive_eltype(init_params) <: Complex && alg.strategy isa QuadratureTraining) &&
        error("QuadratureTraining cannot be used with complex parameters. Use other strategies.")

    init_params = if alg.param_estim
        if p isa Tuple
            throw(
                ArgumentError(
                    "NNODE received tuple parameters for parameter estimation. " *
                        "Pass a numeric vector such as [a, b] as the ODEProblem parameters."
                )
            )
        end

        ComponentArray(; depvar = init_params, p)
    else
        ComponentArray(; depvar = init_params)
    end

    @assert !isinplace(prob) "The NNODE solver only supports out-of-place ODE definitions, i.e. du=f(u,p,t)."

    strategy = if alg.strategy === nothing
        if dt !== nothing
            GridTraining(dt)
        else
            QuadratureTraining(;
                quadrature_alg = QuadGKJL(),
                reltol = convert(eltype(u0), reltol), abstol = convert(eltype(u0), abstol),
                maxiters, batch = 0
            )
        end
    else
        alg.strategy
    end

    inner_f = if reactant
        generate_loss(
            strategy, phi, f, autodiff, tspan, p, batch, ode_batch_eval, param_estim;
            alg.adtype
        )
    else
        generate_loss(strategy, phi, f, autodiff, tspan, p, batch, ode_batch_eval, param_estim)
    end

    if !isempty(dataset) &&
            (length(dataset) < 3 || !(dataset isa Vector{<:Vector{<:AbstractFloat}}))
        error("Invalid dataset. The dataset would be a timeseries (x̂,t,W) with type: Vector{Vector{AbstractFloat}")
    end

    if isempty(dataset) && param_estim && isnothing(additional_loss)
        error("Dataset or an additional loss is required for Inverse problems performing Parameter Estimation.")
    elseif isempty(dataset) && estim_collocate
        error("Dataset is required for Inverse problems performing Parameter Estimation using the Data Quadrature loss function.")
    end

    n_output = length(u0)
    L2lossData = generate_L2lossData(dataset, phi, n_output)
    L2loss2 = generate_L2loss2(f, autodiff, dataset, phi, n_output)

    # Creates OptimizationFunction Object from total_loss
    function total_loss(θ, opt_p)
        L2_loss = inner_f(θ, opt_p)

        if param_estim && estim_collocate
            L2_loss = L2_loss + L2lossData(θ, phi) + L2loss2(θ, phi)
        elseif param_estim && !isempty(dataset)
            L2_loss = L2_loss + L2lossData(θ, phi)
        end
        if additional_loss !== nothing
            L2_loss = L2_loss + additional_loss(phi, θ)
        end
        if tstops !== nothing
            num_tstops_points = length(tstops)
            tstops_loss_func = evaluate_tstops_loss(
                phi, f, autodiff, tstops, p, batch, param_estim
            )
            tstops_loss = tstops_loss_func(θ, phi)
            if strategy isa GridTraining
                num_original_points = length(tspan[1]:(strategy.dx):tspan[2])
            elseif strategy isa Union{WeightedIntervalTraining, StochasticTraining}
                num_original_points = strategy.points
            else
                return L2_loss + tstops_loss
            end
            total_original_loss = L2_loss * num_original_points
            total_tstops_loss = tstops_loss * num_tstops_points
            total_points = num_original_points + num_tstops_points
            L2_loss = (total_original_loss + total_tstops_loss) / total_points
        end
        return L2_loss
    end

    opt_algo = something(
        alg.adtype, ifelse(strategy isa QuadratureTraining, AutoForwardDiff(), AutoZygote())
    )
    optf = OptimizationFunction(total_loss, opt_algo)

    plen = maxiters === nothing ? 6 : ndigits(maxiters)
    progress_callback = function (p, l)
        @SciMLMessage(
            () -> if maxiters === nothing
                @sprintf("[NNODE]\tIter: [%*d]\tLoss: %g", plen, p.iter, l)
            else
                @sprintf("[NNODE]\tIter: [%*d/%d]\tLoss: %g", plen, p.iter, maxiters, l)
            end,
            verbosity, :training_progress
        )
        return l < abstol
    end

    optprob = if reactant
        OptimizationProblem(optf, init_params, collect(tspan[1]:(strategy.dx):tspan[2]))
    else
        OptimizationProblem(optf, init_params)
    end
    res = solve(optprob, opt; callback = progress_callback, maxiters, alg.kwargs...)

    #solutions at timepoints
    if saveat isa Number
        ts = collect(tspan[1]:saveat:tspan[2])
    elseif saveat isa AbstractArray
        ts = saveat
    elseif dt !== nothing
        ts = collect(tspan[1]:dt:tspan[2])
    elseif save_everystep
        ts = collect(range(tspan[1], tspan[2], length = 100))
    else
        ts = [tspan[1], tspan[2]]
    end

    if u0 isa Number
        u = [first(phi(t, res.u)) for t in ts]
    else
        u = [phi(t, res.u) for t in ts]
    end

    sol = SciMLBase.build_solution(
        prob, alg, ts, u; k = res, dense = true,
        interp = NNODEInterpolation(phi, res.u), calculate_error = false,
        retcode = ReturnCode.Success, original = res, resid = res.objective
    )

    SciMLBase.has_analytic(prob.f) &&
        SciMLBase.calculate_solution_errors!(
        sol; timeseries_errors = true, dense_errors = false
    )

    return sol
end
