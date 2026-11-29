using Test, Lux, Reactant, Statistics

module Poisson
    include("../src/examples/poisson_reactant.jl")
end

module Brusselator
    include("../src/examples/brusselator_reactant.jl")
end

function poisson_batch(model, xy, output_span)
    u, p, q = map(layer -> StatefulLuxLayer{true}(layer, (;), (;)), model)
    residual, _, _ = Poisson.poisson_residual(p, q, xy, output_span)
    loss, _, _ = Poisson.physics_loss_function(u, p, q, xy, output_span)
    return residual, loss
end

function brusselator_batch(model, xyt, denorm, α, time_span)
    u, v = map(layer -> StatefulLuxLayer{true}(layer, (;), (;)), model)
    forcing = Brusselator.f_batch(denorm(xyt))
    return Brusselator.pde_residual(u, v, xyt, α, forcing, time_span)
end

const reactant = reactant_device(; force = true)

@testset "Poisson collocation residual" begin
    xy = Float32[0.2 0.5 0.7; 0.4 0.5 0.6]
    π32 = Float32(pi)
    sinx = x -> sin.(π32 .* x[1:1, :])
    siny = x -> sin.(π32 .* x[2:2, :])

    for output_span in (1.0f0, 0.05f0)
        u = WrappedFunction(x -> sinx(x) .* siny(x) ./ (2.0f0 * π32^2 * output_span))
        p = WrappedFunction(x -> cos.(π32 .* x[1:1, :]) .* siny(x) ./ (2.0f0 * π32 * output_span))
        q = WrappedFunction(x -> sinx(x) .* cos.(π32 .* x[2:2, :]) ./ (2.0f0 * π32 * output_span))

        residual, loss = @jit poisson_batch((u, p, q), reactant(xy), output_span)
        @test size(residual) == (1, size(xy, 2))
        @test maximum(abs, Array(residual)) < 5.0f-6
        @test Float32(loss) < 1.0f-10
    end
end

@testset "Brusselator collocation residuals in physical time" begin
    time_span = 11.5f0
    α = 0.001f0
    xyt = Float32[0.3 0.8 0.3; 0.6 0.6 0.6; 0.1 0.2 0.05]
    denorm = Brusselator.inv(Brusselator.Normalizer(Float32[0, 0, 0], Float32[1, 1, time_span]))
    forcing = Float32[5, 0, 0]
    @test Brusselator.f_batch(denorm(xyt)) == forcing

    u = WrappedFunction(x -> x[1:1, :] .^ 2 .+ 2.0f0 .* x[2:2, :] .^ 2 .+ 3.0f0 .* x[3:3, :])
    v = WrappedFunction(x -> 2.0f0 .* x[1:1, :] .^ 2 .- x[2:2, :] .^ 2 .- 2.0f0 .* x[3:3, :])
    x, y, τ = eachrow(xyt)
    u_ref = @. x^2 + 2.0f0 * y^2 + 3.0f0 * τ
    v_ref = @. 2.0f0 * x^2 - y^2 - 2.0f0 * τ
    res_u_ref = @. 3.0f0 / time_span - (1.0f0 + u_ref^2 * v_ref - 4.4f0 * u_ref + α * 6.0f0 + forcing)
    res_v_ref = @. -2.0f0 / time_span - (3.4f0 * u_ref - u_ref^2 * v_ref + α * 2.0f0)

    res_u, res_v = @jit brusselator_batch((u, v), reactant(xyt), denorm, α, time_span)
    @test size(res_u) == size(res_v) == (1, size(xyt, 2))
    @test maximum(abs, vec(Array(res_u)) .- res_u_ref) < 2.0f-6
    @test maximum(abs, vec(Array(res_v)) .- res_v_ref) < 2.0f-6

    model = (; u, v)
    ps = st = (; u = (;), v = (;))
    points = reactant(xyt)
    initial = (points, reactant(Lux.apply(u, xyt, (;), (;))[1]), reactant(Lux.apply(v, xyt, (;), (;))[1]))
    boundary = (points, points, points, points)
    _, _, stats = @jit Brusselator.loss_fn(model, ps, st, (points, initial, boundary, denorm, α, time_span))
    @test Float32(stats.loss_pde) ≈ mean(abs2, res_u_ref) + mean(abs2, res_v_ref) atol = 1.0f-6
end
