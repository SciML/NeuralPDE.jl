# [Training Strategies](@id training_strategies)

Training strategies are the choices for how the points are sampled for the definition
of the physics-informed loss.

For `PhysicsInformedNN`, the collocation points of every equation and boundary condition
are parameters of the generated `OptimizationProblem`. The strategy decides how many
points each equation gets, how they are drawn and how the pointwise residuals are
reduced into a cost:

  - `GridTraining`: tensor-product grid, mean of the squared residuals. Interior points of
    the PDEs exclude the coordinate values pinned by the boundary conditions.
  - `StochasticTraining`: uniformly distributed random points, mean of the squared
    residuals. Points refresh during training.
  - `QuasiRandomTraining`: quasi-Monte Carlo points, mean of the squared residuals;
    points refresh during training when the strategy has `resampling = true` (the default).
  - `QuadratureTraining`: tensor-product Gauss–Legendre nodes (`quadrature_alg =
    GaussLegendre(n = ...)`), quadrature of the squared residual normalized by the domain
    measure.

By default, `PhysicsInformedNN` saves a collocation callback in the system metadata of the
generated `OptimizationProblem` for strategies that resample. Optimisers.jl rules such as Adam
trigger the refresh between iterations, so each loss and gradient evaluation uses a
fixed batch. The user callback runs before the refresh and can stop the solve. When
Optimisers returns the best iterate, its batch is restored before Optimisers computes
the final gradient and calls the callback again.

To keep a fixed batch for your problem, construct the discretizer with
`PhysicsInformedNN(chain, strategy; resampling = false)`. For a custom schedule,
disable automatic refresh and call [`resample!`](@ref) from your callback with
the active parameters. Quasi-Newton and interior-point optimizers use a fixed batch,
as do grid and quadrature rules and standalone `init`.

## Recommendations

`QuasiRandomTraining` with its default `LatinHyperCubeSample()` is a well-rounded training
strategy which can be used for most situations. It scales well for high dimensional
spaces and is GPU-compatible. `QuadratureTraining` can lead to faster or more robust
convergence on smooth low-dimensional problems.

`GridTraining` should only be used for testing purposes and should not be relied upon for real
training cases. `StochasticTraining` achieves a lower convergence rate in the quasi-Monte Carlo
methods and thus `QuasiRandomTraining` should be preferred in most cases. `WeightedIntervalTraining` can only be used with ODEs (`NNODE`).

## Resampling and quasi-Newton optimizers

`StochasticTraining` and `QuasiRandomTraining` (with `resampling = true`) redraw their
collocation points automatically between iterations of Optimisers.jl rules such as
`Adam`, using the sampling generator of [`PhysicsInformedNN`](@ref). To use a custom
schedule, construct the discretizer with `resampling = false` and call
[`resample!`](@ref) from a `solve` callback. For a reproducible stochastic draw
independent of the discretization's stream, pass `rng = Xoshiro(seed)` to
[`resample!`](@ref).

Quasi-Newton optimizers (`BFGS`/`LBFGS`) build up an approximation of the curvature of
the loss (the Hessian or its inverse) across iterations. Resampling the collocation
points replaces the objective the curvature was estimated for, so the accumulated
history is stale and the next quasi-Newton step can be worse than a fresh first-order
step. Resampling therefore belongs in a first-order phase: run `Adam` (or another
first-order optimizer), then switch to `BFGS`/`LBFGS` on fixed collocation points for
the final refinement:

```julia
sol1 = solve(prob, Adam(0.01); maxiters = 500)
sol2 = solve(remake(prob; u0 = sol1.original_sol.u), BFGS(); maxiters = 500)
```

## API

```@docs
GridTraining
StochasticTraining
QuasiRandomTraining
QuadratureTraining
WeightedIntervalTraining
```

## Extending the collocation interface

```@docs
NeuralPDE.collocation_count
NeuralPDE.sample_points
NeuralPDE.resamples
NeuralPDE.uses_quadrature_weights
```
