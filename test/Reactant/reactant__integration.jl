using OptimizationReactant
include(joinpath(@__DIR__, "..", "helpers", "nnode_reactant_fixtures.jl"))
using Optimization: OptimizationFunction, OptimizationBase
using ADTypes: AutoReactant
using StableRNGs: StableRNG

# The loss NNODE builds for AutoReactant, compiled and differentiated by OptimizationReactant, without `solve`.
function compiled_loss(chain, u0, f, p, autodiff, ode_batch_eval; tspan = NR_TSPAN, ps = nr_params(chain, Float64))
    phi, θ = nr_phi_theta(chain, tspan[1], u0, ps)
    grid = collect(tspan[1]:NR_DX:tspan[2])
    loss = NeuralPDE.generate_loss(
        GridTraining(NR_DX), phi, f, autodiff, tspan, p, true, ode_batch_eval, false;
        adtype = AutoReactant()
    )
    fi = OptimizationBase.instantiate_function(
        OptimizationFunction(loss, AutoReactant()), θ, AutoReactant(), grid; g = true
    )
    G = similar(θ)
    fi.grad(G, θ, grid)
    return (; L = fi.f(θ, grid), G, θ, phi, ps, grid)
end

# (name, chain, u0, RHS passed to NNODE, pointwise RHS for references, p, ode_batch_eval)
const CASES = (
    ("S pointwise", nr_chain(1), NR_u0S, nr_fS, nr_fS, NR_pS, false),
    ("V pointwise", nr_chain(2), NR_u0V, nr_fV, nr_fV, NR_pV, false),
    ("V batched", nr_chain(2), NR_u0V, nr_fVb, nr_fV, NR_pV, true),
)

@testset "I1/I2: autodiff = false objective (master and independent FD reference)" begin
    for (name, chain, u0, f, f_point, p, obe) in CASES
        c = compiled_loss(chain, u0, f, p, false, obe)
        legacy = NeuralPDE.generate_loss(GridTraining(NR_DX), c.phi, f, false, NR_TSPAN, p, true, obe, false)
        @test c.L ≈ legacy(c.θ, nothing) rtol = 1.0e-7
        L_ref = nr_loss_fd(chain, nr_st(chain), 0.0, u0, f_point, p, c.ps, c.grid)
        @test c.L ≈ L_ref rtol = 1.0e-7
    end
end

@testset "I3: autodiff = true objective vs exact per-point loss" begin
    for (name, chain, u0, f, f_point, p, obe) in CASES
        c = compiled_loss(chain, u0, f, p, true, obe)
        @test c.L ≈ nr_loss_exact(chain, nr_st(chain), 0.0, u0, f_point, p, c.ps, c.grid) rtol = 1.0e-12
    end
    chain = nr_chainC()
    c = compiled_loss(chain, nr_u0C(), nr_fC, NR_pC, true, false; tspan = NR_TSPAN_C, ps = nr_params(chain))
    @test c.L isa Real
    @test c.L ≈ nr_loss_exact(chain, nr_st(chain), 0.0, nr_u0C(), nr_fC, NR_pC, c.ps, c.grid) rtol = 1.0e-12
end

@testset "I4: outer gradient, Float64" begin
    for (name, chain, u0, f, f_point, p, obe) in (CASES[1], CASES[3])
        c = compiled_loss(chain, u0, f, p, true, obe)
        st = nr_st(chain)
        G_ref = ForwardDiff.gradient(q -> nr_loss_exact(chain, st, 0.0, u0, f_point, p, q, c.grid), c.ps)
        @test nr_relnorm(c.G.depvar, G_ref) ≤ 1.0e-10
    end
    name, chain, u0, f, f_point, p, obe = CASES[1]
    c = compiled_loss(chain, u0, f, p, false, obe)
    st = nr_st(chain)
    ϵ = sqrt(eps(Float64))
    G_ref = ForwardDiff.gradient(q -> nr_loss_fd(chain, st, 0.0, u0, f_point, p, q, c.grid; ϵ), c.ps)
    @test nr_relnorm(c.G.depvar, G_ref) ≤ 1.0e-6
end

@testset "I5: complex outer gradient along real and imaginary directions" begin
    chain = nr_chainC()
    st = nr_st(chain)
    c = compiled_loss(chain, nr_u0C(), nr_fC, NR_pC, true, false; tspan = NR_TSPAN_C, ps = nr_params(chain))
    L_ref(q) = nr_loss_exact(chain, st, 0.0, nr_u0C(), nr_fC, NR_pC, q, c.grid)
    rng = StableRNG(2)
    for k in 1:2, kind in (:real, :imag)
        w = ComponentArray(randn(rng, length(c.ps)), getaxes(c.ps))
        v = kind === :real ? complex.(w) : im .* w
        d = real(dot(c.G.depvar, v))
        d_ref = ForwardDiff.derivative(a -> L_ref(c.ps .+ a .* v), 0.0)
        @test abs(d_ref) ≥ 1.0e-3
        @test abs(d - d_ref) / abs(d_ref) ≤ 1.0e-10
    end
end
