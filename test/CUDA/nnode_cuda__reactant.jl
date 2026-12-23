using LuxCUDA, CUDA
include(joinpath(@__DIR__, "..", "helpers", "nnode_reactant_fixtures.jl"))
using MLDataDevices: CUDADevice
using Optimisers: Adam

# T11b: the legacy GPU path (no adtype). On master 3887ece8 it reaches 2.13e-3 with this network, seed and K
# (RTX 3050 Ti); atol is twice that, rounded up.
const K_T11B = 500
const ATOL_T11B = 5.0e-3

@testset "T11b: legacy CUDA path accuracy" begin
    @test CUDA.functional()
    chain = nr_chain(2)
    ps = CUDADevice()(nr_params(chain))
    @test getdata(ps) isa CUDA.CuArray
    alg = NNODE(chain, Adam(0.01), ps; strategy = GridTraining(NR_DX), ode_batch_eval = true)
    sol = solve(ODEProblem(nr_fVb, NR_u0V, NR_TSPAN, NR_pV), alg; maxiters = K_T11B, verbose = false)
    @test maximum(t -> maximum(abs, Array(sol(t)) .- nr_uV(t)), NR_EVAL) ≤ ATOL_T11B
end

# XLA would otherwise reserve most of the GPU memory that CUDA.jl already uses in this process.
ENV["XLA_REACTANT_GPU_PREALLOCATE"] = "false"
using OptimizationReactant, Reactant
using ADTypes: AutoReactant
Reactant.set_default_backend("gpu")

function traced_dudt(phi, θ, ts)
    ext = Base.get_extension(NeuralPDE, :NeuralPDEReactantExt)
    g(θ, ts) = ext.reactant_dudt(phi, ts, θ, true)
    return Array(Reactant.@jit g(Reactant.to_rarray(θ), Reactant.to_rarray(ts)))
end

Reactant.with_config(; dot_general_precision = Reactant.PrecisionConfig.HIGHEST) do
    @testset "T11a: traced du/dt on the GPU" begin
        chain = nr_chain(1)
        for (T, tol) in ((Float64, 1.0e-12), (Float32, 1.0e-5))
            ps = nr_params(chain, T)
            phi, θ = nr_phi_theta(chain, zero(T), T(NR_u0S), ps)
            d = traced_dudt(phi, θ, T.(NR_GRID))
            d_ref = nr_dudt_ref(chain, nr_st(chain), 0.0, NR_u0S, ComponentArray{Float64}(ps), NR_GRID)
            @test nr_relerr(d, d_ref) ≤ tol
        end
    end

    @testset "T11d: AutoReactant NNODE end to end on the GPU" begin
        chain = nr_chain(1)
        alg = NNODE(chain, Adam(0.01), nr_params(chain); strategy = GridTraining(NR_DX), adtype = AutoReactant())
        sol = solve(ODEProblem(nr_fS, NR_u0S, NR_TSPAN, NR_pS), alg; maxiters = 500, verbose = false)
        @test maximum(abs, [sol(t) - nr_uS(t) for t in NR_EVAL]) ≤ 5.0e-3
    end
end
