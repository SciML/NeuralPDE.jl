module NeuralPDEReactantExt

using Enzyme: Enzyme, Const, Duplicated, Forward
using NeuralPDE: NeuralPDE, ODEPhi, cdev
using Reactant: Reactant, @allowscalar, @trace

# All-ones forward JVP of the batched trial solution: column i is u'(tᵢ) when column i of
# phi(ts) depends only on tᵢ (see the `autodiff` keyword of NNODE).
function NeuralPDE.ode_dfdx(phi::ODEPhi, ts::Reactant.AnyTracedRVector, θ, autodiff::Bool)
    if autodiff
        return only(
            Enzyme.autodiff(
                Forward, (φ, q, t) -> φ(cdev, t, q), Duplicated, Const(phi), Const(θ),
                Duplicated(ts, fill!(similar(ts), one(eltype(ts))))
            )
        )
    end
    ϵ = sqrt(max(eps(eltype(ts)), eps(real(eltype(θ)))))
    return (phi(cdev, ts .+ ϵ, θ) .- phi(cdev, ts, θ)) ./ ϵ
end

# A traced loop keeps one copy of `f` in the compiled program instead of one per grid point.
function NeuralPDE.reactant_pointwise_loss(phi::ODEPhi, f, autodiff::Bool, ts, θ, p)
    out = phi(cdev, ts, θ)
    du = NeuralPDE.ode_dfdx(phi, ts, θ, autodiff)
    acc = abs2(zero(eltype(out)))
    if phi.u0 isa Number
        @trace for i in 1:length(ts)
            acc += @allowscalar abs2(f(out[1, i], p, ts[i]) - du[1, i])
        end
    else
        @trace for i in 1:length(ts)
            acc += @allowscalar sum(abs2, f(out[:, i], p, ts[i]) .- du[:, i])
        end
    end
    return acc / length(ts)
end

end
