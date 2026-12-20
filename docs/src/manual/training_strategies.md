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

By default, `PhysicsInformedNN` enables automatic refresh between iterations of
`solve(prob, optimizer)` for resampling strategies with Optimisers.jl rules such as Adam.
The user callback runs before the refresh and can stop the solve. The refresh uses the
active batch from the callback state. When Optimisers returns the best iterate, its batch
is restored before Optimisers computes the final gradient and calls the callback again.

To keep a fixed batch for your problem, construct the discretizer with
`PhysicsInformedNN(chain, strategy; resampling = false)`. You can also pass
`resampling = false` to `solve` for a single run. For a custom schedule, disable
automatic refresh and call [`resample!`](@ref) from your callback with the active
parameters. Quasi-Newton, interior-point, and other optimizers, grid and quadrature rules,
and standalone `init` use a fixed batch.

## Recommendations

`QuasiRandomTraining` with its default `LatinHyperCubeSample()` is a well-rounded training
strategy which can be used for most situations. It scales well for high dimensional
spaces and is GPU-compatible. `QuadratureTraining` can lead to faster or more robust
convergence on smooth low-dimensional problems.

`GridTraining` should only be used for testing purposes and should not be relied upon for real
training cases. `StochasticTraining` achieves a lower convergence rate in the quasi-Monte Carlo
methods and thus `QuasiRandomTraining` should be preferred in most cases. `WeightedIntervalTraining` can only be used with ODEs (`NNODE`).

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
