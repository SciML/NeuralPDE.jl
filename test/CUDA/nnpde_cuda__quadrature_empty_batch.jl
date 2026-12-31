using CUDA, Integrals, NeuralPDE, SciMLBase, Test, Zygote

mutable struct EmptyBatchProbe{Host} <: SciMLBase.AbstractIntegralAlgorithm
    prototype::Any
    parameters::Any
end

NeuralPDE._requires_host_quadrature(::EmptyBatchProbe{true}) = true

function SciMLBase.solve(
        prob::SciMLBase.IntegralProblem, alg::EmptyBatchProbe{Host}; kwargs...
    ) where {Host}
    alg.parameters = prob.p
    alg.prototype = prob.f(CUDA.zeros(Float64, 1, 0), prob.p)
    return (; u = Host ? ones(Float64, 1) : CUDA.ones(Float64, 1))
end

@testset "QuadratureTraining skips CUDA empty prototype batches" begin
    probe = EmptyBatchProbe{true}(nothing, nothing)
    residuals = function (x, θ)
        isempty(x) && error("residual cannot evaluate an empty CUDA batch")
        return θ .* x
    end
    parameters = CUDA.fill(2.0, 1)
    strategy = QuadratureTraining(quadrature_alg = probe)
    loss = NeuralPDE.get_loss_function(
        parameters, residuals, [0.0], [1.0], Float64, strategy
    )

    @test only(loss(parameters)) == 1.0
    @test probe.prototype isa Vector{Float64}
    @test isempty(probe.prototype)

    native_probe = EmptyBatchProbe{false}(nothing, nothing)
    native_strategy = QuadratureTraining(quadrature_alg = native_probe)
    native_loss = NeuralPDE.get_loss_function(
        parameters, residuals, [0.0], [1.0], Float64, native_strategy
    )

    @test only(Array(native_loss(parameters))) == 1.0
    @test native_probe.prototype isa CuArray{Float64, 1}
    @test isempty(native_probe.prototype)
    @test native_probe.parameters === parameters
end

@testset "QuadratureTraining evaluates residuals on CUDA" begin
    residuals = (x::CuArray{Float64}, θ::CuArray{Float64}) -> θ .* x
    parameters = CUDA.fill(2.0, 1)
    strategy = QuadratureTraining(
        quadrature_alg = CubatureJLh(), reltol = 1.0e-8, abstol = 1.0e-8,
        maxiters = 10_000, batch = 16
    )
    loss = NeuralPDE.get_loss_function(
        parameters, residuals, [0.0], [1.0], Float64, strategy
    )

    @test only(loss(parameters)) ≈ 4 / 3
    gradient = only(Zygote.gradient(p -> only(loss(p)), parameters))
    @test gradient isa CuArray{Float64, 1}
    @test only(Array(gradient)) ≈ 4 / 3

    # The integrand's pullback receives a cotangent that Float32 would round.
    scaled_gradient = only(Zygote.gradient(p -> only(loss(p)) / 3, parameters))
    @test scaled_gradient isa CuArray{Float64, 1}
    @test only(Array(scaled_gradient)) ≈ 4 / 9 rtol = 1.0e-12
end
