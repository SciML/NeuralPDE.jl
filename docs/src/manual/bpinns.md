# Bayesian PINN Solvers

Using the Bayesian PINN solvers, we can solve ODEs and PDEs and also simultaneously
perform parameter estimation on them.

!!! note "Loading the Bayesian PINN extension"

    The `BNNODE` constructor and the `ahmc_bayesian_pinn_ode` and `ahmc_bayesian_pinn_pde` samplers require the Bayesian extension. You can construct and discretize a `BayesianPINN` before loading that extension. To enable sampling, load `AdvancedHMC`, `MCMCChains`, and `LogDensityProblems` alongside `NeuralPDE`:

    ```julia
    using ModelingToolkit, NeuralPDE, SciMLBase, AdvancedHMC, MCMCChains, LogDensityProblems
    ```

    Without those packages loaded, calling `BNNODE(...)` /
    `ahmc_bayesian_pinn_ode(...)` / `ahmc_bayesian_pinn_pde(...)` will raise a
    `MethodError` because the extension methods are not in scope.

The ODE solver `BNNODE` uses [`ahmc_bayesian_pinn_ode`](@ref) at a lower level.
PDE systems use [`BayesianPINN`](@ref) with [`ahmc_bayesian_pinn_pde`](@ref): the
discretizer lowers the `PDESystem` through the same residual `System` as
[`PhysicsInformedNN`](@ref), and each residual cost becomes a Gaussian likelihood
over its collocation batch for AdvancedHMC sampling. Adam warm starts keep this
shared batch fixed so every chain samples the same likelihood.

Supply per-variable observation matrices through `BayesianPINN(...; dataset = ...)`
to condition the posterior on measured values. The sampler compares those values
to the network predictions at the supplied coordinates using `l2std`.

```@docs
NeuralPDE.BayesianPINN
SciMLBase.symbolic_discretize(::PDESystem, ::NeuralPDE.BayesianPINN)
NeuralPDE.ahmc_bayesian_pinn_ode
NeuralPDE.ahmc_bayesian_pinn_pde
NeuralPDE.BPINNstats
NeuralPDE.BPINNsolution
```
