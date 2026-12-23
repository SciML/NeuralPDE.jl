using OptimizationReactant
include(joinpath(@__DIR__, "..", "helpers", "nnode_reactant_fixtures.jl"))
using Optimization: OptimizationFunction, OptimizationBase
using ADTypes: AutoReactant
using StableRNGs: StableRNG

# The loss NNODE builds for AutoReactant, compiled and differentiated by OptimizationReactant, without `solve`.
function compiled_loss(
        chain, u0, f, p, autodiff, ode_batch_eval; tspan = NR_TSPAN, ps = nr_params(chain, Float64), dx = NR_DX
    )
    phi, θ = nr_phi_theta(chain, tspan[1], u0, ps)
    grid = collect(tspan[1]:dx:tspan[2])
    loss = NeuralPDE.generate_loss(
        GridTraining(dx), phi, f, autodiff, tspan, p, true, ode_batch_eval, false;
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
    # Float32 θ on a Float64 grid: the step is √eps(Float32), not √eps(Float64).
    chain = nr_chain(1)
    c = compiled_loss(chain, NR_u0S, nr_fS, NR_pS, false, false; ps = nr_params(chain, Float32))
    @test eltype(c.θ) == Float32
    @test eltype(c.grid) == Float64
    legacy = NeuralPDE.generate_loss(GridTraining(NR_DX), c.phi, nr_fS, false, NR_TSPAN, NR_pS, true, false, false)
    @test c.L ≈ legacy(c.θ, nothing) rtol = 1.0e-7
    @test c.L ≈ nr_loss_fd(chain, nr_st(chain), 0.0, NR_u0S, nr_fS, NR_pS, c.ps, c.grid) rtol = 1.0e-7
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

@testset "I6: Float32 state and θ with a Float64 RHS (pointwise)" begin
    # Forward differences: the traced loop compiles and promotes; values are checked on the JVP path below.
    for (chain, u0, f, p) in ((nr_chain(1), 0.5f0, nr_fS, NR_pS), (nr_chain(2), Float32[0.5, 1.0], nr_fV, NR_pV)),
            dx in (0.01f0, 1.0f0, 2.0f0)
        tspan = (0.0f0, 1.0f0)
        c = compiled_loss(chain, u0, f, p, false, false; tspan, ps = nr_params(chain, Float32), dx)
        @test eltype(c.θ) == Float32 && eltype(c.grid) == Float32 && eltype(u0) == Float32
        @test eltype(p) == Float64
        @test length(c.grid) == (dx == 0.01f0 ? 101 : dx == 1.0f0 ? 2 : 1)
        @test c.L isa Float64
        @test isfinite(c.L) && c.L ≥ 0
        @test all(isfinite, c.G)
    end
    for (chain, u0, f, p) in ((nr_chain(1), 0.5f0, nr_fS, NR_pS), (nr_chain(2), Float32[0.5, 1.0], nr_fV, NR_pV))
        tspan = (0.0f0, 1.0f0)
        c = compiled_loss(chain, u0, f, p, true, false; tspan, ps = nr_params(chain, Float32), dx = 0.01f0)
        @test eltype(c.θ) == Float32 && eltype(c.grid) == Float32
        @test c.L isa Float64
        @test all(isfinite, c.G)
        @test c.L ≈ nr_loss_exact(chain, nr_st(chain), 0.0f0, u0, f, p, c.ps, c.grid) rtol = 1.0e-6
    end
end
