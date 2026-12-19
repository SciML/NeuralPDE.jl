# `Reactant.@jit` is a macro: Reactant must be loaded at top level, before the testset is expanded.
using Reactant
include(joinpath(@__DIR__, "..", "helpers", "nnode_reactant_fixtures.jl"))

# du/dt on the traced path (all-ones forward JVP) against per-point ForwardDiff of an independent trial function.
function traced_dudt(phi, θ, ts)
    ext = Base.get_extension(NeuralPDE, :NeuralPDEReactantExt)
    g(θ, ts) = ext.reactant_dudt(phi, ts, θ, true)
    return Array(Reactant.@jit g(Reactant.to_rarray(θ), Reactant.to_rarray(ts)))
end

@testset "U1: traced du/dt, Float64 and ComplexF64" begin
    for (name, chain, u0) in (("S", nr_chain(1), NR_u0S), ("V", nr_chain(2), NR_u0V))
        ps = nr_params(chain, Float64)
        phi, θ = nr_phi_theta(chain, 0.0, u0, ps)
        d = traced_dudt(phi, θ, NR_GRID)
        d_ref = nr_dudt_ref(chain, nr_st(chain), 0.0, u0, ps, NR_GRID)
        @test size(d) == size(d_ref)
        @test nr_relerr(d, d_ref) ≤ 1.0e-12
    end

    chain = nr_chainC()
    ps = nr_params(chain)
    ts = collect(NR_TSPAN_C[1]:NR_DX:NR_TSPAN_C[2])
    phi, θ = nr_phi_theta(chain, 0.0, nr_u0C(), ps)
    d = traced_dudt(phi, θ, ts)
    d_ref = nr_dudt_ref(chain, nr_st(chain), 0.0, nr_u0C(), ps, ts)
    @test eltype(d) <: Complex
    @test nr_relerr(d, d_ref) ≤ 1.0e-12
end

@testset "U2: traced du/dt, Float32" begin
    chain = nr_chain(1)
    ps32 = nr_params(chain, Float32)
    ts32 = Float32.(NR_GRID)
    phi, θ = nr_phi_theta(chain, 0.0f0, 0.5f0, ps32)
    d = traced_dudt(phi, θ, ts32)
    d_ref = nr_dudt_ref(chain, nr_st(chain), 0.0, NR_u0S, ComponentArray{Float64}(ps32), NR_GRID)
    @test eltype(d) === Float32
    @test nr_relerr(d, d_ref) ≤ 1.0e-5
    # Characterisation only (not a requirement): the forward difference at the same precision.
    d_fd = NeuralPDE.ode_dfdx(phi, ts32, θ, false)
    @info "U2 Float32 du/dt relative error" jvp = nr_relerr(d, d_ref) fd = nr_relerr(d_fd, d_ref)
end

@testset "U3: all-ones JVP on a batch-coupled model" begin
    # Not a contract of NNODE: such models violate the documented precondition Φθ(t)[:, i] = φθ(tᵢ).
    chain = Chain(Dense(1 => 16, tanh), WrappedFunction(x -> x .+ mean(x; dims = 2)), Dense(16 => 1))
    ps = nr_params(chain, Float64)
    st = nr_st(chain)
    phi, θ = nr_phi_theta(chain, 0.0, NR_u0S, ps)
    d = vec(traced_dudt(phi, θ, NR_GRID))

    batched(ts) = vec(NR_u0S .+ ts' .* first(chain(ts', ps, st)))
    rowsums = ForwardDiff.jacobian(batched, NR_GRID) * ones(length(NR_GRID))
    perpoint = vec(nr_dudt_ref(chain, st, 0.0, NR_u0S, ps, NR_GRID))

    @test nr_relerr(d, rowsums) ≤ 1.0e-12
    @test nr_relerr(d, perpoint) > 1.0e-2
end
