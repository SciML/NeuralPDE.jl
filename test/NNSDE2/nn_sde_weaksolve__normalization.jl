using NeuralPDE, Distributions, Integrals, Zygote, Test
using NeuralPDE: normalization_mass, resolve_norm_loss_alg

# A Gaussian of amplitude p[1] centred at p[2], narrow next to the interval it is
# integrated over. Its mass and the derivative of that mass in the amplitude are both the
# enclosed probability.
scaled_normal(x, p) = p[1] * pdf(Normal(p[2], 0.01), x)
enclosed(mu) = cdf(Normal(mu, 0.01), 4.0) - cdf(Normal(mu, 0.01), -4.0)

# A Lorentzian centred at 0.5, whose mass over [0, 1] is elementary.
lorentz(x, p) = (p[1] / pi) / ((x - 0.5)^2 + p[1]^2)
exact_lorentz_mass(c) = (2 / pi) * atan(0.5 / c)

function check_mass_and_amplitude_gradient(d, lo, hi, alg)
    exact = cdf(d, hi) - cdf(d, lo)
    density(x, p) = p[1] * pdf(d, x)
    mass(a) = normalization_mass(density, lo, hi, [a], alg)
    @test mass(1.0) ≈ exact rtol = 1.0e-4
    return @test Zygote.gradient(mass, 1.0)[1] ≈ exact rtol = 1.0e-4
end

function check_default_mass_and_amplitude_gradient(d, initial, lo, hi)
    alg = resolve_norm_loss_alg(nothing, lo, hi, initial)
    return check_mass_and_amplitude_gradient(d, lo, hi, alg)
end

@testset "default normalization rule tracks quantiles" begin
    mixture = MixtureModel(
        [Normal(0.375, 0.001), Normal(0.625, 0.001)], Categorical([0.5, 0.5])
    )
    check_default_mass_and_amplitude_gradient(mixture, mixture, 0.0, 1.0)

    # The rule is selected once from the initial condition, then reused as the density
    # contracts during training.
    check_default_mass_and_amplitude_gradient(
        Normal(0.375, 0.001), Normal(0.375, 0.1), 0.0, 1.0
    )
    capped = Normal(0.50048828125, 1.0e-6)
    check_default_mass_and_amplitude_gradient(capped, capped, 0.0, 1.0)

    coincident = Normal(0.5, 1.0e-20)
    err = try
        resolve_norm_loss_alg(nothing, 0.0, 1.0, coincident)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("pass `norm_loss_alg` explicitly", sprint(showerror, err))
    explicit_rule = QuadGKJL()
    @test resolve_norm_loss_alg(explicit_rule, 0.0, 1.0, coincident) === explicit_rule
end

@testset "default normalization rule follows the narrowest mixture component" begin
    # A mixture's own quartiles sit between its peaks, so they say nothing about how wide
    # either peak is. Component order must not change the spacing the rule picks.
    narrow = Normal(0.13, 0.001)
    wide = Normal(0.35, 0.02)
    shift = 0.462
    for (components, weights) in (
            ([narrow, wide], [0.7, 0.3]),
            ([wide, narrow], [0.3, 0.7]),
        )
        rule = resolve_norm_loss_alg(nothing, 0.0, 1.0, MixtureModel(components, weights))
        translated = MixtureModel(
            [Normal(mean(c) + shift, std(c)) for c in components], weights
        )
        check_mass_and_amplitude_gradient(translated, 0.0, 1.0, rule)
    end
end

@testset "default normalization rule resolves uneven mixture weights" begin
    mixture = MixtureModel([Normal(-1.0, 1.0e-6), Normal(1.0, 1.0e-6)], [0.99, 0.01])
    alg = resolve_norm_loss_alg(nothing, -2.0, 2.0, mixture)
    @test length(alg.breakpoints) - 1 <= 1032
    check_mass_and_amplitude_gradient(mixture, -2.0, 2.0, alg)
end

@testset "default normalization rule validates distinct knots near machine precision" begin
    normal = Normal(0.5, 1.0e-14)
    rule = try
        resolve_norm_loss_alg(nothing, 0.0, 1.0, normal)
    catch err
        err isa ArgumentError || rethrow()
        err
    end
    if rule isa ArgumentError
        @test occursin("enclosed CDF probability", sprint(showerror, rule))
        @test occursin("pass `norm_loss_alg` explicitly", sprint(showerror, rule))
    else
        check_mass_and_amplitude_gradient(normal, 0.0, 1.0, rule)
    end
end

@testset "default normalization rule resolves a translated peak" begin
    density = Normal(0.8, 0.001)
    rule = resolve_norm_loss_alg(nothing, 0.0, 1.0, Normal(0.375, 0.001))
    check_mass_and_amplitude_gradient(density, 0.0, 1.0, rule)

    evaluations = Ref(0)
    function counted_pdf(x, d)
        evaluations[] += 1
        return pdf(d, x)
    end
    normalization_mass(counted_pdf, 0.0, 1.0, density, rule)
    @test evaluations[] <= 1755
end

@testset "default normalization rule integrates signed functions" begin
    rule = resolve_norm_loss_alg(nothing, 0.0, 1.0, Normal(0.5, 1.0))
    integrand(x, p) = p[1] * (1 + 10 * (x - 0.5) + 0.02 * cospi(136 * x))
    mass(a) = normalization_mass(integrand, 0.0, 1.0, [a], rule)
    @test mass(1.0) ≈ 1.0 atol = 1.0e-4
    @test only(Zygote.gradient(mass, 1.0)) ≈ 1.0 atol = 1.0e-4
end

@testset "default normalization rule validates upper-tail mass" begin
    d = Normal()
    rule = resolve_norm_loss_alg(nothing, 9.0, 10.0, d)
    mass = normalization_mass((x, p) -> pdf(p, x), 9.0, 10.0, d, rule)
    @test mass ≈ exp(logdiffcdf(d, 10.0, 9.0)) rtol = 1.0e-4
end

@testset "default normalization rule supports Cauchy priors" begin
    truncated_cauchy = truncated(Cauchy(0.375, 0.01), 0.0, 1.0)
    check_default_mass_and_amplitude_gradient(truncated_cauchy, truncated_cauchy, 0.0, 1.0)
    cauchy = Cauchy(0.375, 0.001)
    check_default_mass_and_amplitude_gradient(cauchy, cauchy, 0.0, 1.0)
end

@testset "narrow peak with the default rule" begin
    for mu in (0.5, 1.0, -3.1)
        alg = resolve_norm_loss_alg(nothing, -4.0, 4.0, Normal(mu, 0.01))
        @test normalization_mass(scaled_normal, -4.0, 4.0, [1.0, mu], alg) ≈
            enclosed(mu) rtol = 1.0e-4
        g = Zygote.gradient(
            a -> normalization_mass(scaled_normal, -4.0, 4.0, [a, mu], alg), 1.0
        )[1]
        @test g ≈ enclosed(mu) rtol = 1.0e-4
    end
end

@testset "narrow peak with the caller's rule" begin
    alg = resolve_norm_loss_alg(QuadGKJL(), 0.0, 1.0, Normal(0.5, 0.01))
    @test alg isa QuadGKJL
    for c in (0.1, 0.01)
        @test normalization_mass(lorentz, 0.0, 1.0, [c], alg) ≈
            exact_lorentz_mass(c) rtol = 1.0e-4
    end
end
