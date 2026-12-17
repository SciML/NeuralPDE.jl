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
- `norm_loss_alg`: Integration algorithm used by the normalization loss. The default
  applies adaptive Gauss-Kronrod quadrature on uniform spatial panels split further at
  up to nine quantiles of `distrib` and up to nine per positive-weight mixture component.
  The uniform panel width targets about ten standard deviations of a Gaussian with the
  same interquartile range as the narrowest of `distrib` and its positive-weight mixture
  components, with limits of 1,024 uniform panels and 1,032 panels in total after
  clamping and deduplicating knots. A density narrow enough to reach those limits can
  still move off the knots as it evolves, which the initial-mass check cannot see. The automatic rule divides
  an absolute error budget of `1e-4` equally among the panels. It tightens this budget
  if needed to match the enclosed CDF probability of the initial PDF at relative
  tolerance `1e-4`. If it cannot construct
  or validate the rule, the solve throws an `ArgumentError` with instructions to pass
  `norm_loss_alg` explicitly. An explicit algorithm bypasses automatic validation and
  can resolve narrow peaks that move away from the initial quantiles.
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
- `distrib`: Initial probability distribution. For a scalar state, it is conditioned on
  `[x_0, x_end]` and enforced at `t₀` using open spatial cells. The grid uses spacing
  of at most `dx` with bounded local refinement around the quantiles of narrow
  components. Each squared residual is weighted by its cell's share of the interval.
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

# The initial density `pdf(distrib, x)` as a symbolic function of the spatial variable, so
# that the initial condition of `SDEPINN` is enforced on the whole spatial grid. The runtime
# method takes an untyped argument so that it is the most general method of the call.
struct SDEInitialDensity{D}
    distrib::D
end

function (ρ::SDEInitialDensity)(x)
    return convert(float(typeof(x)), Distributions.pdf(ρ.distrib, x))
end

@register_symbolic (ρ::SDEInitialDensity)(x)

function _sdepinn_enclosed_mass(distrib, x_0, x_end)
    lower_cdf = Distributions.cdf(distrib, x_0)
    if lower_cdf > 0.5
        return Distributions.ccdf(distrib, x_0) - Distributions.ccdf(distrib, x_end)
    end
    return Distributions.cdf(distrib, x_end) - lower_cdf
end

function _sdepinn_enclosed_mass(distrib::Distributions.AbstractMixtureModel, x_0, x_end)
    return sum(
        w * _sdepinn_enclosed_mass(c, x_0, x_end)
            for (c, w) in zip(Distributions.components(distrib), Distributions.probs(distrib)) if w > 0
    )
end

"""
    _sdepinn_condition_initial_distribution(distrib, x_0, x_end)

Condition a scalar initial distribution on the spatial domain. The reflecting-boundary
Fokker-Planck problem carries unit mass inside `[x_0, x_end]`; using the unconditioned
density of a distribution with mass outside the domain would otherwise impose an initial
condition whose integral is incompatible with that normalization.
"""
function _sdepinn_condition_initial_distribution(distrib, x_0, x_end)
    mass = try
        _sdepinn_enclosed_mass(distrib, x_0, x_end)
    catch err
        err isa InterruptException && rethrow()
        throw(
            ArgumentError(
                "could not compute the initial distribution mass inside " *
                    "[$(x_0), $(x_end)] for $(repr(distrib)): $(sprint(showerror, err))"
            )
        )
    end
    mass > zero(mass) || throw(
        ArgumentError(
            "the initial distribution $(repr(distrib)) has zero mass inside " *
                "[$(x_0), $(x_end)]"
        )
    )
    isone(mass) && return distrib
    return _sdepinn_truncate(distrib, x_0, x_end, mass)
end

struct _SDEConditionedDensity{D, T} <: Distributions.ContinuousUnivariateDistribution
    prior::D
    lo::T
    hi::T
    mass::T
end

function _sdepinn_truncate(distrib, x_0, x_end, mass)
    if !(distrib isa Distributions.ContinuousUnivariateDistribution)
        return Distributions.truncated(distrib, x_0, x_end)
    end
    lo, hi, mass = promote(x_0, x_end, mass)
    return _SDEConditionedDensity(distrib, lo, hi, mass)
end

Base.minimum(d::_SDEConditionedDensity) = max(d.lo, minimum(d.prior))
Base.maximum(d::_SDEConditionedDensity) = min(d.hi, maximum(d.prior))

function Distributions.pdf(d::_SDEConditionedDensity, x::Real)
    return d.lo <= x <= d.hi ? Distributions.pdf(d.prior, x) / d.mass : zero(d.mass)
end

function Distributions.cdf(d::_SDEConditionedDensity, x::Real)
    x <= d.lo && return zero(d.mass)
    x >= d.hi && return one(d.mass)
    return clamp(_sdepinn_enclosed_mass(d.prior, d.lo, x) / d.mass, 0, 1)
end

function Distributions.ccdf(d::_SDEConditionedDensity, x::Real)
    x <= d.lo && return one(d.mass)
    x >= d.hi && return zero(d.mass)
    return clamp(_sdepinn_enclosed_mass(d.prior, x, d.hi) / d.mass, 0, 1)
end

function _sdepinn_invert_conditioned_cdf(
        d::_SDEConditionedDensity, p::Real; complementary::Bool = false
    )
    lo = float(minimum(d))
    hi = float(maximum(d))
    isnan(p) && return oftype(lo, NaN)
    0 <= p <= 1 || throw(DomainError(p, "probability must be in [0, 1]"))
    if complementary ? isone(p) : iszero(p)
        return lo
    elseif complementary ? iszero(p) : isone(p)
        return hi
    end
    lo < hi || return lo
    use_ccdf = complementary ? (p <= 0.5) : (p > 0.5)
    threshold = use_ccdf ? (complementary ? p : 1 - p) : (complementary ? 1 - p : p)
    while true
        x = lo / 2 + hi / 2
        lo < x < hi || return hi
        below = if use_ccdf
            Distributions.ccdf(d, x) > threshold
        else
            Distributions.cdf(d, x) < threshold
        end
        if below
            lo = x
        else
            hi = x
        end
    end
    return
end

function Distributions.quantile(d::_SDEConditionedDensity, p::Real)
    return _sdepinn_invert_conditioned_cdf(d, p)
end

function Distributions.cquantile(d::_SDEConditionedDensity, s::Real)
    return _sdepinn_invert_conditioned_cdf(d, s; complementary = true)
end

Distributions.pdf(d::_SDEConditionedDensity, x::Num) = Distributions.pdf(d, unwrap(x))
Distributions.cdf(d::_SDEConditionedDensity, x::Num) = Distributions.cdf(d, unwrap(x))
Distributions.quantile(d::_SDEConditionedDensity, p::Num) = Distributions.quantile(d, unwrap(p))

function _sdepinn_truncate(distrib::Distributions.AbstractMixtureModel, x_0, x_end, mass)
    components = Distributions.components(distrib)
    weights = Distributions.probs(distrib) .*
        _sdepinn_enclosed_mass.(components, x_0, x_end)
    inside = findall(>(0), weights)
    conditioned = [
        _sdepinn_condition_initial_distribution(components[i], x_0, x_end) for i in inside
    ]
    return Distributions.MixtureModel(conditioned, weights[inside] ./ sum(weights[inside]))
end

function _sdepinn_initial_distribution(prob, alg::SDEPINN)
    prob.u0 isa Number || return alg.distrib
    return _sdepinn_condition_initial_distribution(alg.distrib, alg.x_0, alg.x_end)
end

struct _SDEGridTraining{G, W} <: AbstractTrainingStrategy
    grid::G
    initial_windows::W
end

_sdepinn_initial_block(kind, ivpos) =
    kind == :bc && length(ivpos) == 1 && only(ivpos) == 1

_uses_quadrature_weights(::_SDEGridTraining, kind, ivpos) = _sdepinn_initial_block(kind, ivpos)

function _sdepinn_initial_panels(strategy::_SDEGridTraining, (lb, ub))
    lo, hi = only(lb), only(ub)
    T = typeof(lo)
    base_dx = T(first(strategy.grid.dx))
    windows = NTuple{3, T}[]
    knots = T[lo, hi]
    for (a, b, dx) in strategy.initial_windows
        left, right = clamp(T(a), lo, hi), clamp(T(b), lo, hi)
        left < right || continue
        push!(windows, (left, right, max(T(dx), (right - left) / 128)))
        push!(knots, left, right)
    end
    sort!(unique!(knots))
    return map(1:(length(knots) - 1)) do i
        left, right = knots[i], knots[i + 1]
        dx = base_dx
        for (a, b, step) in windows
            if a <= left && right <= b
                dx = min(dx, step)
            end
        end
        npoints = max(ceil(Int, (right - left) / dx), length(left:base_dx:right))
        (left, right, npoints)
    end
end

function collocation_count(strategy::_SDEGridTraining, kind, ivpos, bounds, pinned)
    if _sdepinn_initial_block(kind, ivpos)
        return sum(last, _sdepinn_initial_panels(strategy, bounds))
    end
    return collocation_count(strategy.grid, kind, ivpos, bounds, pinned)
end

function sample_points(strategy::_SDEGridTraining, block::ResidualBlock, rng)
    if !_sdepinn_initial_block(block.kind, block.ivpos)
        return sample_points(strategy.grid, block, rng)
    end
    lb, ub = block.bounds
    T = eltype(lb)
    width = only(ub) - only(lb)
    X = Matrix{T}(undef, 1, block.npoints)
    W = similar(X)
    offset = 0
    for (left, right, npoints) in _sdepinn_initial_panels(strategy, block.bounds)
        step = (right - left) / npoints
        for i in 1:npoints
            X[1, offset + i] = left + (i - T(0.5)) * step
            W[1, offset + i] = step / width
        end
        offset += npoints
    end
    return X, W
end

_sdepinn_components(distrib) = (distrib,)
function _sdepinn_components(distrib::Distributions.AbstractMixtureModel)
    return (c for (c, w) in zip(Distributions.components(distrib), Distributions.probs(distrib)) if w > 0)
end

_sdepinn_quantile(distrib, p) = Distributions.quantile(distrib, p)

function _sdepinn_quantile(distrib::Distributions.AbstractMixtureModel, p)
    lo, hi = extrema(c -> _sdepinn_quantile(c, p), _sdepinn_components(distrib))
    lo < hi || return lo
    # The component quantiles bracket the mixture quantile up to rounding in the CDF.
    Distributions.cdf(distrib, lo) >= p && return lo
    while true
        x = lo / 2 + hi / 2
        lo < x < hi || return hi
        if Distributions.cdf(distrib, x) < p
            lo = x
        else
            hi = x
        end
    end
    return
end

function _sdepinn_training_strategy(prob, alg::SDEPINN, initial_distrib = _sdepinn_initial_distribution(prob, alg))
    windows = NTuple{3, Float64}[]
    if prob.u0 isa Number
        gaussian_iqr = 2 * Distributions.quantile(Distributions.Normal(), 0.75)
        for component in _sdepinn_components(initial_distrib)
            knots = try
                map(p -> _sdepinn_quantile(component, p), (1.0e-10, 0.25, 0.75, 1 - 1.0e-10))
            catch err
                err isa InterruptException && rethrow()
                continue
            end
            lo, q1, q3, hi = knots
            iqr = q3 - q1
            step = iqr / (4 * gaussian_iqr)
            if 0 < step < alg.dx
                push!(windows, (max(lo, q1 - 16 * iqr), min(hi, q3 + 16 * iqr), step))
            end
        end
    end
    t₀, t₁ = prob.tspan
    dt = (t₁ - t₀) / alg.Nt
    return _SDEGridTraining(GridTraining([alg.dx, dt]), windows)
end

struct _NormLossAlg{A, T}
    alg::A
    breakpoints::Vector{T}
    abstol::Float64
end

"""
    resolve_norm_loss_alg(norm_loss_alg, x_0, x_end, distrib)

Prepare and validate the automatic normalization quadrature before automatic
differentiation, then reuse it on each time slice.
"""
function resolve_norm_loss_alg(norm_loss_alg, x_0, x_end, distrib)
    norm_loss_alg === nothing || return norm_loss_alg
    mass_tolerance = 1.0e-4
    tail_probability = mass_tolerance / 10_000
    probabilities = (
        tail_probability, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75,
        0.875, 1 - tail_probability,
    )

    invalid_rule(reason) = ArgumentError(
        "could not select the default normalization quadrature for initial " *
            "distribution $(repr(distrib)): $reason; pass `norm_loss_alg` explicitly"
    )
    function quantiles_for(d)
        qs = try
            map(p -> _sdepinn_quantile(d, p), probabilities)
        catch err
            err isa InterruptException && rethrow()
            throw(invalid_rule("could not compute quantiles of $(repr(d)) ($(sprint(showerror, err)))"))
        end
        all(isfinite, qs) || throw(invalid_rule("nonfinite quantiles of $(repr(d))"))
        allunique(qs) || throw(
            invalid_rule("could not resolve the quantiles of $(repr(d)) at floating-point precision")
        )
        return qs
    end

    mixture_quantiles = quantiles_for(distrib)
    knots = [x_0, x_end, mixture_quantiles...]
    quantile_sets = [mixture_quantiles]
    if distrib isa Distributions.AbstractMixtureModel
        for (component, weight) in zip(Distributions.components(distrib), Distributions.probs(distrib))
            weight > 0 || continue
            component_quantiles = quantiles_for(component)
            append!(knots, component_quantiles)
            push!(quantile_sets, component_quantiles)
        end
    end

    breakpoints = Set(clamp.(knots, x_0, x_end))
    max_panels = 1032
    uniform_limit = min(1024, max_panels - (length(breakpoints) - 2))
    uniform_limit >= 1 || throw(invalid_rule("quantile knots exceed the $max_panels-panel limit"))
    # A mixture's own interquartile range measures the distance between its peaks, not the
    # width of any one of them, so the narrowest component is what sets the spacing.
    interquartile_range = minimum(qs -> qs[7] - qs[3], quantile_sets)
    gaussian_iqr = 2 * Distributions.quantile(Distributions.Normal(), 0.75)
    panel_width = 10 * (interquartile_range / gaussian_iqr)
    panel_count = min(ceil(Int, clamp((x_end - x_0) / panel_width, 4, 1024)), uniform_limit)
    union!(breakpoints, range(x_0, x_end; length = panel_count + 1))
    sorted_breakpoints = sort!(collect(breakpoints))

    expected_mass = try
        _sdepinn_enclosed_mass(distrib, x_0, x_end)
    catch err
        err isa InterruptException && rethrow()
        throw(invalid_rule("could not compute enclosed CDF probability ($(sprint(showerror, err)))"))
    end
    initial_pdf(x, d) = Distributions.pdf(d, x)
    alg = QuadGKJL()
    for tolerance in (mass_tolerance, mass_tolerance / 10, mass_tolerance / 100)
        rule = _NormLossAlg(alg, sorted_breakpoints, tolerance)
        mass = try
            normalization_mass(initial_pdf, x_0, x_end, distrib, rule)
        catch err
            err isa InterruptException && rethrow()
            throw(invalid_rule("could not integrate the initial PDF ($(sprint(showerror, err)))"))
        end
        isapprox(mass, expected_mass; rtol = mass_tolerance) && return rule
    end
    throw(
        invalid_rule(
            "integrated initial PDF mass does not match the enclosed CDF probability " *
                "$expected_mass within relative tolerance $mass_tolerance"
        )
    )
end

"""
    normalization_mass(integrand, x_0, x_end, θ, norm_loss_alg)

Integrate `integrand` over `[x_0, x_end]` for the normalization loss.
"""
function normalization_mass(integrand, x_0, x_end, θ, norm_loss_alg)
    if norm_loss_alg isa _NormLossAlg
        (; alg, breakpoints, abstol) = norm_loss_alg
        panel_count = length(breakpoints) - 1
        panel_abstol = abstol / panel_count
        masses = map(1:panel_count) do i
            prob = IntegralProblem(integrand, (breakpoints[i], breakpoints[i + 1]), θ)
            solve(prob, alg; reltol = 0, abstol = panel_abstol)[1]
        end
        return sum(masses)
    end
    prob = IntegralProblem(integrand, (x_0, x_end), θ)
    return solve(prob, norm_loss_alg; reltol = 1.0e-4, abstol = 1.0e-4)[1]
end

"""
    _sdepinn_pdesystem(prob, alg::SDEPINN)

Build the Fokker-Planck `PDESystem` that `SDEPINN` trains on: the PDE in `(X, T)`, the
initial density at `t₀` and zero-flux boundary conditions at `x_0` and `x_end`.
"""
function _sdepinn_pdesystem(prob, alg::SDEPINN, initial_distrib = _sdepinn_initial_distribution(prob, alg))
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
        (p̂(X, t₀) - SDEInitialDensity(initial_distrib)(X) ~ P(0),)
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
        x_0, x_end, Nt, dx, λ_norm, optimalg, norm_loss_alg,
        initial_parameters, rng, adtype, chain,
    ) = alg

    initial_distrib = _sdepinn_initial_distribution(prob, alg)
    norm_loss_alg = resolve_norm_loss_alg(norm_loss_alg, x_0, x_end, initial_distrib)

    dt = (t₁ - t₀) / Nt
    ts = collect(t₀:dt:t₁)

    pdesys = _sdepinn_pdesystem(prob, alg, initial_distrib)

    # Additional losses
    # TODO Handle normloss and ICloss for vector NN outputs !! -> will need to adjst x0, x_end, u0 handling for this

    σ_var_bc = 0.05 # must be narrow, dirac deltra function centering. (smaller this is, we drop NN from a taller point to learn)
    function norm_loss(phi, θ)
        loss = P(0)
        for t in ts
            # define integrand as a function of x only (t fixed)
            # perform ∫ f(x) dx over [x_0, x_end]
            phi_normloss(x, θ) = u0 isa Number ? first(phi([x, t], θ)) : phi([x, t], θ)
            I_est = normalization_mass(phi_normloss, x_0, x_end, θ, norm_loss_alg)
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
        _sdepinn_training_strategy(prob, alg, initial_distrib);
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
