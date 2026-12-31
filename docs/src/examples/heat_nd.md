# Heat equation in `d` dimensions with array notation

A PDE in many space dimensions does not need one symbol per coordinate. Declaring
`@parameters t x[1:d]` makes `u(t, x)` a function of `1 + d` scalars (see
[Array arguments](@ref)), and the Laplacian is a sum over `Differential.(collect(x))`
written once, whatever `d` is. This page solves

```math
\partial_t u = \sum_{i=1}^{d} \partial_{x_i}^2 u, \qquad t \in [0, 1], \; x \in [0, 1]^d,
```

whose solution for the initial and boundary data below is
``u(t, x) = \sum_i x_i^2 + 2 d\, t``.

Symbolics does not ship a Laplacian operator, so the sum is written with a generator.
The boundary condition on each of the `2d` faces of the cube is built in a loop by
replacing one entry of the vector argument with the fixed value `0.0` or `1.0`.

```@example heat_nd
using NeuralPDE, Lux, OptimizationOptimisers, Random
using DomainSets: Interval

d = 5
@parameters t x[1:d]
@variables u(..)
xs = collect(x)
Dt = Differential(t)
Dxx = [Differential(xi)^2 for xi in xs]

eq = Dt(u(t, x)) ~ sum(D(u(t, x)) for D in Dxx)

analytic(t, x) = sum(abs2, x) + 2 * length(x) * t
bcs = [u(0.0, x) ~ sum(abs2, xs)]
for i in 1:d, v in (0.0, 1.0)
    face = [j == i ? v : xs[j] for j in 1:d]
    push!(bcs, u(t, face) ~ sum(abs2, face) + 2 * d * t)
end
domains = [t ∈ Interval(0.0, 1.0); [xi ∈ Interval(0.0, 1.0) for xi in xs]]
@named sys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
```

The network takes the packed input `[t; x]`, so its first layer has `d + 1` inputs.
`eval_points` is the number of points per independent variable of the grid on which the
solution is stored (`sol[u(t, x)]` is a tensor product of these grids, with
`eval_points^(1 + d)` entries), so it is kept small here.

```@example heat_nd
chain = Chain(Dense(d + 1, 32, tanh), Dense(32, 32, tanh), Dense(32, 1))
disc = PhysicsInformedNN(
    chain, QuasiRandomTraining(500; bcs_points = 50); eval_points = 4, rng = Xoshiro(0)
)
prob = discretize(sys, disc)
sol = solve(prob, Adam(0.005); maxiters = 2000)
nothing # hide
```

The trained network is evaluated at a scalar `t` and a length-`d` vector with
`sol(t, xvec; dv = u(t, x))` and compared with the analytic solution at random points:

```@example heat_nd
Xtest = rand(Xoshiro(2), d, 200)
ts = rand(Xoshiro(3), 200)
err = [abs(sol(ts[k], Xtest[:, k]; dv = u(t, x)) - analytic(ts[k], Xtest[:, k]))
       for k in 1:200]
(maximum = maximum(err), mean = sum(err) / length(err))
```
