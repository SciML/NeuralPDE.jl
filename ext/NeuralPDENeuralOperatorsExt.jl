module NeuralPDENeuralOperatorsExt

using NeuralPDE: NeuralPDE, GridTraining, PINOPhi, StochasticTraining
using NeuralOperators: DeepONet
using Random: Random
using SciMLBase: ODEProblem

function NeuralPDE.dfdx(phi::PINOPhi{C, T}, x::Tuple, θ) where {C <: DeepONet, T}
    p, t = x
    branch_left, branch_right = p, p
    trunk_left, trunk_right = t .+ sqrt(eps(eltype(t))), t
    x_left = (branch_left, trunk_left)
    x_right = (branch_right, trunk_right)
    return (phi(x_left, θ) .- phi(x_right, θ)) ./ sqrt(eps(eltype(t)))
end

function NeuralPDE.physics_loss(
        phi::PINOPhi{C, T}, prob::ODEProblem, x::Tuple, θ
    ) where {C <: DeepONet, T}
    p, t = x
    f = prob.f
    out = phi(x, θ)
    if size(p, 1) == 1
        f_vec = reduce(
            hcat,
            [
                reduce(vcat, [f(out[j, i], p[1, i], t[j]) for j in axes(t, 2)])
                    for i in axes(p, 2)
            ]
        )
    else
        f_vec = reduce(
            hcat,
            [
                reduce(vcat, [f(out[j, i], p[:, i], t[j]) for j in axes(t, 2)])
                    for i in axes(p, 2)
            ]
        )
    end
    du = NeuralPDE.dfdx(phi, x, θ)
    norm = prod(size(du))
    return sum(abs2, du .- f_vec) / norm
end

function NeuralPDE.initial_condition_loss(
        phi::PINOPhi{C, T}, prob::ODEProblem, x, θ
    ) where {C <: DeepONet, T}
    p, t = x
    # NeuralOperators 0.6+ requires 2D trunk input
    t0 = reshape([prob.tspan[1]], (1, 1))
    x0 = (p, t0)
    u = phi(x0, θ)
    u0 = size(prob.u0, 1) == 1 ? fill(prob.u0, size(u)) :
        reduce(vcat, [fill(u0, size(u)) for u0 in prob.u0])
    norm = prod(size(u0))
    return sum(abs2, u .- u0) / norm
end

function NeuralPDE.get_trainset(
        strategy::GridTraining, chain::DeepONet, bounds, number_of_parameters, tspan;
        rng = Random.default_rng()
    )
    dt = strategy.dx
    p_ = [range(start = b[1], length = number_of_parameters, stop = b[2]) for b in bounds]
    p = vcat([collect(reshape(p_i, 1, size(p_i, 1))) for p_i in p_]...)
    t_ = collect(tspan[1]:dt:tspan[2])
    # NeuralOperators 0.6+ requires 2D trunk input
    t = reshape(t_, 1, size(t_, 1))
    return (p, t)
end

function NeuralPDE.get_trainset(
        strategy::StochasticTraining, chain::DeepONet,
        bounds, number_of_parameters, tspan;
        rng = Random.default_rng()
    )
    p = reduce(
        vcat,
        [
            (bound[2] .- bound[1]) .* rand(rng, 1, number_of_parameters) .+ bound[1]
                for bound in bounds
        ]
    )
    # NeuralOperators 0.6+ requires 2D trunk input
    t = (tspan[2] .- tspan[1]) .* rand(rng, 1, strategy.points) .+ tspan[1]
    return (p, t)
end

function NeuralPDE._pino_interp(::DeepONet, phi, t::AbstractArray, θ, p::AbstractArray)
    return phi((p, t), θ)
end

function NeuralPDE._pino_interp(::DeepONet, phi, t::Number, θ, p::AbstractArray)
    # NeuralOperators 0.6+ requires 2D trunk input
    t_ = reshape([t], 1, 1)
    return phi((p, t_), θ)
end

function NeuralPDE._pino_validate_dims(
        ::DeepONet, phi, init_params, bounds, number_of_parameters, rng
    )
    # Use length(bounds) as branch input dimension - this is the number of parameters
    in_dim = length(bounds)
    u = rand(rng, in_dim, number_of_parameters)
    # NeuralOperators 0.6+ requires 2D trunk input
    v = rand(rng, 1, 10)
    x = (u, v)
    phi(x, init_params)
    return nothing
end

end # module
