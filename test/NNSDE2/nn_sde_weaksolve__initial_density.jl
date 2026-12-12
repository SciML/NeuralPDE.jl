using NeuralPDE, Distributions, Test, Zygote

@testset "Scalar initial density away from u0" begin
    # On [-1, 1] this reflected heat mode has unit mass and the right value at
    # u0 = 0 for every amplitude. Only amplitude zero gives the uniform initial law.
    xs = -1.0:0.05:1.0
    t₀ = 0.25
    function density(xt, a)
        x = xt[1:1, :]
        t = xt[2:2, :]
        return @. 0.5 + a * sinpi(x / 2) * exp(-π^2 * (t - t₀) / 8)
    end
    loss = NeuralPDE._sdepinn_initial_loss(Uniform(-1, 1), xs, t₀)
    a = 0.1
    scale = sum(abs2, sinpi.(xs ./ 2)) / length(xs)
    @test loss(density, 0.0) == 0
    @test loss(density, a) ≈ a^2 * scale
    @test only(Zygote.gradient(b -> loss(density, b), a)) ≈ 2a * scale
end
