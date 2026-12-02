"""
    SDEPINN(;
        chain, x_0, x_end, optimalg = nothing, norm_loss_alg = nothing,
        initial_parameters = nothing, rng = Random.default_rng(),
        adtype = AutoZygote(), Nt = 20, dx = 0.05, σ_var_bc = 0.05,
        λ_ic = 1.0, λ_norm = 1.0, distrib = Normal(0.5, 0.01), strategy = nothing,
        autodiff = true, batch = false, param_estim = false, dataset = nothing,
        additional_loss = nothing, kwargs...
    )

Solve an `SDEProblem` by training a physics-informed neural network on its associated
Fokker-Planck equation over the spatial interval from `x_0` to `x_end`.

## Keyword Arguments

- `chain`: Neural network used to represent the probability density.
- `x_0`, `x_end`: Lower and upper endpoints of the spatial domain.
- `optimalg`: Optimizer used to train the network, or a vector/tuple of optimizers run
  in sequence; each stage warm-starts from the previous stage's parameters and is given
  `maxiters` iterations (`maxiters` may itself be a vector/tuple with one entry per stage).
- `norm_loss_alg`: Integration algorithm used by the normalization loss.
- `initial_parameters`: Initial network parameters. NeuralPDE draws them from `rng` when
  omitted.
- `rng`: Random number generator for network parameter initialization when
  `initial_parameters` is omitted. `SDEPINN` always uses `GridTraining`, so `rng`
  does not affect collocation points.
- `adtype`: AD backend of the training objective. Defaults to `AutoZygote()` because the
  normalization loss calls `Integrals.solve` on `norm_loss_alg`, which Enzyme cannot
  differentiate (`EnzymeRuntimeActivityError`).
- `Nt`: Number of temporal training points.
- `dx`: Spatial grid spacing used to evaluate the solution.
- `σ_var_bc`: Width of the Gaussian approximation to the initial condition.
- `λ_ic`, `λ_norm`: Initial-condition and normalization loss weights.
- `distrib`: Initial probability distribution. For a scalar state, each spatial training node
  targets the average density in its cell, conditioned on `[x_0, x_end]`. The distribution
  must assign positive mass to this interval. Choose `dx` small enough to resolve narrow
  features within the interval.
- `strategy`: Optional training strategy.
- `autodiff`: Whether to use automatic differentiation for temporal derivatives.
- `batch`: Whether to batch training points.
- `param_estim`: Whether to estimate equation parameters with the network parameters.
- `dataset`: Optional observed data used during training.
- `additional_loss`: Optional function that contributes an additional training loss.
- `kwargs`: Additional keyword arguments forwarded to the Optimization.jl solve.

## Example

```julia
using Integrals, Lux, NeuralPDE, OptimizationOptimJL

chain = Chain(Dense(2, 16, tanh), Dense(16, 1))
alg = SDEPINN(
    chain = chain,
    optimalg = BFGS(),
    norm_loss_alg = HCubatureJL(),
    x_0 = -4.0,
    x_end = 4.0,
)
```
"""
@concrete struct SDEPINN <: SciMLBase.AbstractSDEAlgorithm
    chain <: AbstractLuxLayer
    optimalg
    norm_loss_alg
    initial_parameters
    rng <: AbstractRNG
    adtype

    # domain + discretization
    x_0::Float64
    x_end::Float64
    Nt::Int
    dx::Float64

    # IC & normalization
    σ_var_bc::Float64
    λ_ic::Float64
    λ_norm::Float64
    distrib::Distributions.Distribution

    # solver options
    strategy <: Union{Nothing, AbstractTrainingStrategy}
    autodiff::Bool
    batch::Bool
    param_estim::Bool

    dataset <: Union{Nothing, Vector, Vector{<:Vector}}
    additional_loss <: Union{Nothing, Function}
    kwargs
end

function SDEPINN(;
        chain,
        optimalg = nothing,
        norm_loss_alg = nothing,
        initial_parameters = nothing,
        rng::AbstractRNG = Random.default_rng(),
        adtype = AutoZygote(),
        x_0,
        x_end,
        Nt = 20,
        dx = 0.05,
        σ_var_bc = 0.05,
        λ_ic = 1.0,
        λ_norm = 1.0,
        distrib = Normal(0.5, 0.01),
        strategy = nothing,
        autodiff = true,
        batch = false,
        param_estim = false,
        dataset = nothing,
        additional_loss = nothing,
        kwargs...
    )
    return SDEPINN(
        chain,
        optimalg,
        norm_loss_alg,
        initial_parameters,
        rng,
        adtype,
        x_0,
        x_end,
        Nt,
        dx,
        σ_var_bc,
        λ_ic,
        λ_norm,
        distrib,
        strategy,
        autodiff,
        batch,
        param_estim,
        dataset,
        additional_loss,
        kwargs
    )
end

# The cell-average initial density as a symbolic function of the spatial variable, so
# that the initial condition of `SDEPINN` is enforced on the whole spatial grid. The runtime
# method takes an untyped argument so that it is the most general method of the call.
struct SDEInitialDensity{B, V}
    boundaries::B
    values::V
end

function (ρ::SDEInitialDensity)(x)
    cell = searchsortedlast(ρ.boundaries, x) + 1
    return convert(float(typeof(x)), ρ.values[cell])
end

@register_symbolic (ρ::SDEInitialDensity)(x)

function _sdepinn_log_subtract(larger, smaller)
    return larger <= smaller ? oftype(larger, -Inf) : larger + log(-expm1(smaller - larger))
end

function _sdepinn_log_add(a, b)
    larger, smaller = max(a, b), min(a, b)
    return isfinite(larger) ? larger + log1p(exp(smaller - larger)) : larger
end

function _sdepinn_log_quadrature_mass(distrib, lower, upper)
    width = upper - lower
    midpoint = lower + width / 2
    offset = sqrt(3 / 5) * width / 2
    left = Distributions.logpdf(distrib, midpoint - offset)
    center = Distributions.logpdf(distrib, midpoint)
    right = Distributions.logpdf(distrib, midpoint + offset)
    return log(width) + _sdepinn_log_add(log(5 / 18) + _sdepinn_log_add(left, right), log(4 / 9) + center)
end

function _sdepinn_log_cell_mass(distrib, lower, upper)
    # Use the smaller tail to keep interval probabilities resolvable when the CDF rounds to one.
    if Distributions.cdf(distrib, lower) > 0.5
        larger = Distributions.logccdf(distrib, lower)
        smaller = Distributions.logccdf(distrib, upper)
    else
        larger = Distributions.logcdf(distrib, upper)
        smaller = Distributions.logcdf(distrib, lower)
    end
    if distrib isa Distributions.ContinuousUnivariateDistribution &&
            isfinite(larger) && abs(larger - smaller) <= min(sqrt(eps(larger)), 1.0e-3)
        # Integrate in log space when cancellation dominates the cumulative difference.
        log_mass = _sdepinn_log_quadrature_mass(distrib, lower, upper)
        isfinite(log_mass) && return log_mass
    end
    return _sdepinn_log_subtract(larger, smaller)
end

function _sdepinn_log_cell_mass(distrib::Distributions.Uniform, lower, upper)
    a, b = Distributions.params(distrib)
    width = min(upper, b) - max(lower, a)
    return width > 0 ? log(width) - log(b - a) : -Inf
end

_sdepinn_log_atom(distrib, x) = -Inf
_sdepinn_log_atom(distrib::Distributions.DiscreteUnivariateDistribution, x) =
    Distributions.logpdf(distrib, x)

function _sdepinn_log_atom(distrib::Distributions.Censored{<:Any, Distributions.Continuous}, x)
    return _sdepinn_affine_log_atom(zero(x), one(x), distrib, x)
end

function _sdepinn_mixture_log_mass(log_mass, distrib::Distributions.UnivariateMixture)
    log_masses = [
        log(p) + log_mass(component)
            for (component, p) in zip(Distributions.components(distrib), Distributions.probs(distrib))
            if !iszero(p)
    ]
    scale = maximum(log_masses)
    return isfinite(scale) ? scale + log(sum(mass -> exp(mass - scale), log_masses)) : scale
end

function _sdepinn_log_cell_mass(distrib::Distributions.UnivariateMixture, lower, upper)
    return _sdepinn_mixture_log_mass(distrib) do component
        _sdepinn_log_cell_mass(component, lower, upper)
    end
end

function _sdepinn_log_atom(distrib::Distributions.UnivariateMixture{Distributions.Continuous}, x)
    return _sdepinn_mixture_log_mass(distrib) do component
        _sdepinn_log_atom(component, x)
    end
end

function _sdepinn_affine_preimage(shift, scale, distrib, x)
    a, b = minimum(distrib), maximum(distrib)
    x == shift + scale * a && return a
    x == shift + scale * b && return b
    return (x - shift) / scale
end

function _sdepinn_affine_log_atom(shift, scale, distrib, x)
    return _sdepinn_log_atom(distrib, _sdepinn_affine_preimage(shift, scale, distrib, x))
end

function _sdepinn_affine_log_atom(
        shift, scale, distrib::Distributions.Censored{<:Any, Distributions.Continuous}, x
    )
    (; lower, upper, uncensored) = distrib
    if lower !== nothing && x == shift + scale * lower
        return Distributions.logpdf(distrib, lower)
    elseif upper !== nothing && x == shift + scale * upper
        return Distributions.logpdf(distrib, upper)
    end
    z = _sdepinn_affine_preimage(shift, scale, distrib, x)
    if (lower === nothing || lower < z) && (upper === nothing || z < upper)
        return _sdepinn_affine_log_atom(shift, scale, uncensored, x)
    end
    return -Inf
end

function _sdepinn_affine_log_atom(
        shift, scale, distrib::Distributions.UnivariateMixture{Distributions.Continuous}, x
    )
    return _sdepinn_mixture_log_mass(distrib) do component
        _sdepinn_affine_log_atom(shift, scale, component, x)
    end
end

function _sdepinn_log_atom(distrib::Distributions.LocationScale{<:Any, Distributions.Continuous}, x)
    shift, scale, base = Distributions.params(distrib)
    return _sdepinn_affine_log_atom(shift, scale, base, x)
end

function _sdepinn_log_cell_mass(
        distrib::Distributions.LocationScale{<:Any, Distributions.Continuous}, lower, upper
    )
    shift, scale, base = Distributions.params(distrib)
    return _sdepinn_affine_log_cell_mass(shift, scale, base, lower, upper)
end

function _sdepinn_affine_log_cell_mass(shift, scale, distrib, lower, upper)
    a = _sdepinn_affine_preimage(shift, scale, distrib, lower)
    b = _sdepinn_affine_preimage(shift, scale, distrib, upper)
    scale > 0 && return _sdepinn_log_cell_mass(distrib, a, b)
    # An orientation reversal maps (lower, upper] to [b, a).
    open_mass = _sdepinn_log_subtract(_sdepinn_log_cell_mass(distrib, b, a), _sdepinn_log_atom(distrib, a))
    return _sdepinn_log_add(open_mass, _sdepinn_log_atom(distrib, b))
end

function _sdepinn_affine_log_cell_mass(shift, scale, distrib::Distributions.UnivariateMixture, lower, upper)
    return _sdepinn_mixture_log_mass(distrib) do component
        _sdepinn_affine_log_cell_mass(shift, scale, component, lower, upper)
    end
end

function _sdepinn_initial_density(alg::SDEPINN)
    (; distrib, x_0, x_end, dx) = alg
    x_0 < x_end || throw(ArgumentError("`x_0` must be smaller than `x_end`."))
    T = _param_eltype(alg.initial_parameters)
    points = T(x_0):T(dx):T(x_end)
    # The midpoints separate the existing training nodes into cells that cover the domain.
    S = promote_type(Float64, T)
    boundaries = map(zip(points, Iterators.drop(points, 1))) do (a, b)
        midpoint = S(a) + (S(b) - S(a)) / 2
        a < midpoint < b || throw(ArgumentError("The spatial grid is too fine to separate adjacent cells."))
        return midpoint
    end
    edges = [x_0; boundaries; x_end]
    widths = diff(edges)
    all(>(0), widths) || throw(ArgumentError("The spatial grid must have positive cell widths."))
    log_masses = _sdepinn_log_cell_mass.(Ref(distrib), edges[1:(end - 1)], edges[2:end])
    # CDF differences account for (lower, upper]; include an atom at the left endpoint if present.
    left_atom = _sdepinn_log_atom(distrib, x_0)
    scale = max(left_atom, maximum(log_masses))
    isfinite(scale) || throw(ArgumentError("`distrib` must assign positive mass to [x_0, x_end]."))
    masses = exp.(log_masses .- scale)
    masses[1] += exp(left_atom - scale)
    values = (masses ./ sum(masses)) ./ widths
    return SDEInitialDensity(boundaries, values)
end

"""
    _sdepinn_pdesystem(prob, alg::SDEPINN)

Build the Fokker-Planck `PDESystem` that `SDEPINN` trains on: the PDE in `(X, T)`, the
initial density at `t₀` and zero-flux boundary conditions at `x_0` and `x_end`.
"""
function _sdepinn_pdesystem(prob, alg::SDEPINN)
    (; u0, tspan, f, g, p) = prob
    P = eltype(u0)
    t₀, t₁ = tspan

    absorbing_bc = false
    reflective_bc = true

    (; x_0, x_end, distrib) = alg

    # Define FP PDE
    @parameters X, T
    @variables p̂(..)
    Dx = Differential(X)
    Dxx = Differential(X)^2
    Dt = Differential(T)

    # use product rule to avoid Dx(0) in symbolic equations for BC.
    J(X, T) = prob.f(X, p, T) * p̂(X, T) -
        P(0.5) * (
        ((prob.g(X, p, T))^2 * Dx(p̂(X, T))) +
            (p̂(X, T) * Dx((prob.g(X, p, T))^2))
    )

    # IC symbolic equation form. For a scalar state the initial density is enforced on the
    # whole spatial domain at t₀; the point condition at `u0` alone leaves it undetermined.
    f_icloss = if u0 isa Number
        (p̂(X, t₀) - _sdepinn_initial_density(alg)(X) ~ P(0),)
    else
        (p̂(u0[i], t₀) .- Distributions.pdf(distrib[i], u0[i]) ~ P(0) for i in 1:length(u0))
    end

    eq = Dt(p̂(X, T)) ~ -Dx(f(X, p, T) * p̂(X, T)) +
        P(0.5) * Dxx((g(X, p, T))^2 * p̂(X, T))

    # if we try to use p=0 and normalization it works
    # however if we increase the x domainby  too much on any side:
    # The Normalization PDF mass although "conserved" inside domain
    # can be forced to spread in different regions.

    bcs = [
        # No probability enters or leaves the domain
        # Total mass is conserved
        # Matches an SDE on a truncated but reflecting domain BC

        # IC LOSS (it's getting amplified by the number of training points.)
        f_icloss...,
    ]

    # absorbing Bcs
    if absorbing_bc
        @info "absorbing BCS used"

        bcs = vcat(
            bcs, [
                p̂(x_0, T) ~ P(0),
                p̂(x_end, T) ~ P(0),
            ]...
        )
    end

    # reflecting Bcs
    if reflective_bc
        @info "reflecting BCS used"

        bcs = vcat(
            bcs, [
                J(x_0, T) ~ P(0),
                J(x_end, T) ~ P(0),
            ]...
        )
    end

    domains = [X ∈ (x_0, x_end), T ∈ (t₀, t₁)]

    @named pdesys = PDESystem(eq, bcs, domains, [X, T], [p̂(X, T)])
    return pdesys
end

function SciMLBase.__solve(
        prob::SciMLBase.AbstractSDEProblem,
        alg::SDEPINN,
        args...;
        dt = nothing,
        abtol = 1.0f-6,
        reltol = 1.0f-3,
        saveat = nothing,
        tstops = nothing,
        maxiters = 200,
        verbose = false,
        kwargs...,
    )
    (; u0, tspan) = prob
    P = eltype(u0)
    t₀, t₁ = tspan

    (;
        x_0, x_end, Nt, dx, λ_norm, optimalg, norm_loss_alg, initial_parameters, rng,
        adtype, chain,
    ) = alg

    dt = (t₁ - t₀) / Nt
    ts = collect(t₀:dt:t₁)

    pdesys = _sdepinn_pdesystem(prob, alg)

    # Additional losses
    # TODO Handle normloss and ICloss for vector NN outputs !! -> will need to adjst x0, x_end, u0 handling for this

    σ_var_bc = 0.05 # must be narrow, dirac deltra function centering. (smaller this is, we drop NN from a taller point to learn)
    function norm_loss(phi, θ)
        loss = P(0)
        for t in ts
            # define integrand as a function of x only (t fixed)
            # perform ∫ f(x) dx over [x_0, x_end]
            phi_normloss(x, θ) = u0 isa Number ? first(phi([x, t], θ)) : phi([x, t], θ)
            I_est = solve(
                IntegralProblem(phi_normloss, (x_0, x_end), θ), norm_loss_alg,
                reltol = 1.0e-4, abstol = 1.0e-4, maxiters = 10
            )[1]
            loss += abs2(I_est - P(1))
        end
        return loss
    end

    function combined_additional(phi, θ, _)
        return λ_norm * norm_loss(phi.p̂, θ.p̂)
    end

    # Discretization - GridTraining only
    discretization = PhysicsInformedNN(
        chain,
        GridTraining([dx, dt]);
        init_params = initial_parameters,
        rng = rng,
        additional_loss = combined_additional
    )

    opt_prob = discretize(pdesys, discretization; adtype = adtype)
    md = pinn_metadata(opt_prob)
    net = only(md.networks)
    wrapper = getdefault(net.NN)
    phi = (x, θ) -> wrapper(x, θ)

    cb = function (p, l)
        # DiffEqBase now passes DEVerbosity by default; keep these debug prints opt-in.
        verbose === true || return false
        println("loss = ", l)
        println("norm = ", norm_loss(phi, p.u))
        return false
    end

    opts, iters = _sdepinn_stages(optimalg, maxiters)
    res = nothing
    for (opt, mi) in zip(opts, iters)
        res = Optimization.solve(
            opt_prob, opt; callback = cb, maxiters = mi, kwargs...
        )
        opt_prob = remake(opt_prob; u0 = res.original_sol.u)
    end

    # The PDE solution wrapper is unwrapped so that `res.u` stays the parameter vector.
    return res.original_sol, phi
end

"""
    _sdepinn_stages(optimalg, maxiters)

Normalize `optimalg` / `maxiters` into equal-length stage sequences. A scalar
`maxiters` is broadcast to every stage; a vector/tuple must match `optimalg`.
"""
function _sdepinn_stages(optimalg, maxiters)
    opts = optimalg isa Union{Tuple, AbstractVector} ? optimalg : (optimalg,)
    iters = if maxiters isa Union{Tuple, AbstractVector}
        length(maxiters) == length(opts) || throw(
            ArgumentError(
                "`maxiters` has $(length(maxiters)) entries but `optimalg` has \
                $(length(opts)) stages."
            )
        )
        maxiters
    else
        ntuple(_ -> maxiters, length(opts))
    end
    return opts, iters
end
